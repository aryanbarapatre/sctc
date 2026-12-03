"""Console programs.

Verification route (FVC-onGoing contract; one image per template, stateless):

    enroll <imagefile> <templatefile> <outputfile>
        appends "imagefile templatefile OK|FAIL"
    match <templatefile1> <templatefile2> <outputfile>
        appends "templatefile1 templatefile2 OK|FAIL similarity"

Protected route (three enrollment impressions, one probe):

    sctc_enroll <image1> <image2> <image3> <keyfile> <app_id> <recordfile> <outputfile>
        appends "image1 image2 image3 recordfile OK|FAIL"
    sctc_recover <probeimage> <recordfile> <keyfile> <app_id> <outputfile>
        appends "probeimage recordfile OK|FAIL <hex-key or ->"

The protected programs report only success or failure: never the failure
stage, a score or a symbol count.  Programs read only their arguments and
package-relative frozen assets (the MINDTCT binary, verified by SHA-256, and
the calibration model); they keep no state between calls.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import tempfile

from sctc.identity import MINDTCT_SHA256, sha256_file
from sctc.types import ghost

ASSETS = Path(__file__).resolve().parent / "assets"
MAX_RECORD_BYTES = 200_000


def _safe(text: str) -> str:
    if not text or any(c in text for c in "\r\n\x00"):
        raise ValueError("unsafe path")
    return text


def append_record(output: str, fields: list[str]) -> None:
    line = (" ".join(_safe(f) for f in fields) + "\n").encode("utf-8")
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o600)
    try:
        if os.name == "nt":
            import msvcrt
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        try:
            os.lseek(fd, 0, os.SEEK_END)
            view = memoryview(line)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            if os.name == "nt":
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    finally:
        os.close(fd)


def _atomic_write(path: str, data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".sctc-", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)


def mindtct_path() -> str:
    path = ASSETS / "mindtct.exe"
    if not path.is_file() or sha256_file(path) != MINDTCT_SHA256:
        raise RuntimeError("missing or hash-mismatched bundled MINDTCT")
    return str(path)


def source_dpi(image: str) -> float:
    """500 dpi unless the image carries an explicit resolution tag."""
    try:
        from PIL import Image
        with Image.open(image) as handle:
            dpi = handle.info.get("dpi")
        if dpi and 100 <= float(dpi[0]) <= 2000:
            return float(dpi[0])
    except (OSError, ValueError, TypeError):
        pass
    return 500.0


def enroll_main(argv=None) -> int:
    from sctc.descriptor.template import extract
    from sctc.verify import encode_template
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3:
        return 2
    image, template_file, output = args
    status = "OK"
    try:
        template = extract(image, mindtct=mindtct_path(), source_dpi=source_dpi(image))
        if not template.valid:
            template, status = ghost(template.failure_reason or "invalid"), "FAIL"
    except (OSError, RuntimeError, ValueError) as exc:
        template, status = ghost(f"enrollment_failed:{type(exc).__name__}"), "FAIL"
    try:
        _atomic_write(template_file, encode_template(template))
    except (OSError, ValueError):
        status = "FAIL"
    append_record(output, [image, template_file, status])
    return 0 if status == "OK" else 1


def match_main(argv=None) -> int:
    from sctc.verify import decode_template, similarity
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3:
        return 2
    left, right, output = args
    status, score = "OK", 0.0
    try:
        score = similarity(decode_template(Path(left).read_bytes()), decode_template(Path(right).read_bytes()))
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("invalid similarity")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, IndexError):
        status, score = "FAIL", 0.0
    append_record(output, [left, right, status, format(score, ".17g")])
    return 0 if status == "OK" else 1


def _load_model():
    from sctc.model import Model
    return Model.load(ASSETS / "sctc_model.json")


def _read_key(path: str) -> bytes:
    data = Path(path).read_bytes().strip()
    try:
        key = bytes.fromhex(data.decode("ascii"))
    except (UnicodeDecodeError, ValueError):
        key = data
    if len(key) < 16:
        raise ValueError("application key must contain at least 16 bytes")
    return key


def sctc_enroll_main(argv=None) -> int:
    from sctc.descriptor.template import extract
    from sctc.enrollment.union import EnrollmentError
    from sctc.protect import enroll
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 7:
        return 2
    images, keyfile, app_id, record_file, output = args[:3], args[3], args[4], args[5], args[6]
    status = "OK"
    try:
        model = _load_model()
        templates = [extract(i, mindtct=mindtct_path(), source_dpi=source_dpi(i), envelope=True) for i in images]
        _atomic_write(record_file, enroll(templates, _read_key(keyfile), app_id, model).record)
    except (OSError, RuntimeError, ValueError, EnrollmentError):
        status = "FAIL"
    append_record(output, [*images, record_file, status])
    return 0 if status == "OK" else 1


def sctc_recover_main(argv=None) -> int:
    from sctc.descriptor.template import extract
    from sctc.protect import recover
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 5:
        return 2
    probe, record_file, keyfile, app_id, output = args
    status, value = "FAIL", "-"
    try:
        record = Path(record_file).read_bytes()
        if len(record) > MAX_RECORD_BYTES:
            raise ValueError("record too large")
        template = extract(probe, mindtct=mindtct_path(), source_dpi=source_dpi(probe), envelope=True)
        result = recover(template, record, _read_key(keyfile), app_id, _load_model())
        if result.accepted:
            status, value = "OK", result.final_key.hex()
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        status, value = "FAIL", "-"
    append_record(output, [probe, record_file, status, value])
    return 0 if status == "OK" else 1
