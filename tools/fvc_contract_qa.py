"""Console-contract QA of the Win32 programs enroll.exe and match.exe (FVC-onGoing verification route).

Checks, on copies of the programs placed in a folder whose path contains spaces:
argument handling, record format and append semantics, BMP and TIFF input, ghost templates for unreadable or
unsupported images, rejection of malformed templates, ghost comparisons scoring 0, determinism (identical outputs
for repeated calls), concurrent calls appending intact records, no leftover working files, refusal of a
replaced MINDTCT, per-call time against the 5 s / 3 s limits, and template sizes.

Usage:  python tools/fvc_contract_qa.py [--build build/fvc]
Writes results/fvc/contract_qa.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = Path(os.environ.get("SCTC_DATA", ROOT.parent / "data"))
OUT = ROOT / "results" / "fvc"


def run(exe, *args):
    started = time.perf_counter()
    proc = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True)
    return proc.returncode, time.perf_counter() - started


def records(path: Path):
    data = path.read_bytes().decode("utf-8")
    return data.split("\r\n")[:-1] if data.endswith("\r\n") else None


def main() -> int:
    from PIL import Image
    from sctc.verify import decode_template
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", default=ROOT / "build" / "fvc", type=Path)
    args = parser.parse_args()
    qa = ROOT / "build" / "fvc_qa" / "folder with spaces"
    if qa.parent.exists():
        shutil.rmtree(qa.parent)
    bin_dir, work = qa / "programs", qa / "work files"
    bin_dir.mkdir(parents=True)
    work.mkdir(parents=True)
    for name in ("enroll.exe", "match.exe", "mindtct.exe"):
        shutil.copyfile(args.build / name, bin_dir / name)
    enroll, match = bin_dir / "enroll.exe", bin_dir / "match.exe"
    checks, notes = {}, {}

    # argument handling
    out = work / "usage.txt"
    checks["wrong_argument_count_exit_2_no_record"] = run(enroll, "a", "b")[0] == 2 and run(match)[0] == 2 \
        and not out.exists()

    # enrollment of a TIFF and of the same pixels as an 8-bit BMP
    tif = DATA / "fvc2002" / "DB1_B" / "101_1.tif"
    image = work / "image 101_1.tif"
    shutil.copyfile(tif, image)
    bmp = work / "image 101_1.bmp"
    with Image.open(tif) as handle:
        handle.convert("L").save(bmp)
    enroll_out = work / "enroll output.txt"
    enroll_out.write_bytes(b"existing line\r\n")
    t_tif, t_bmp = work / "t tif.sctv", work / "t bmp.sctv"
    rc1, _ = run(enroll, image, t_tif, enroll_out)
    rc2, _ = run(enroll, bmp, t_bmp, enroll_out)
    lines = records(enroll_out)
    checks["enroll_ok_exit_0"] = rc1 == 0 and rc2 == 0
    checks["append_preserves_existing_content"] = lines is not None and lines[0] == "existing line" and len(lines) == 3
    checks["record_fields"] = lines is not None and lines[1].split() == [str(image).split()[0], *str(image).split()[1:],
                                                                         *str(t_tif).split(), "OK"]
    checks["bmp_and_tiff_give_identical_template"] = t_tif.read_bytes() == t_bmp.read_bytes()
    template = decode_template(t_tif.read_bytes())
    checks["template_self_contained_and_valid"] = template.valid and template.count >= 8

    # determinism
    t_again = work / "t again.sctv"
    run(enroll, image, t_again, enroll_out)
    checks["enroll_deterministic"] = t_again.read_bytes() == t_tif.read_bytes()

    # failures produce ghost templates
    garbage = work / "garbage.tif"
    garbage.write_bytes(b"II*\x00" + os.urandom(2000))
    wide = work / "sixteen bit.tif"
    Image.new("I;16", (300, 300)).save(wide)
    fail_out = work / "fail output.txt"
    ghosts = {}
    for name, source in (("missing", work / "does not exist.tif"), ("corrupt", garbage), ("16-bit", wide)):
        target = work / f"ghost {name}.sctv"
        rc, _ = run(enroll, source, target, fail_out)
        ghost = decode_template(target.read_bytes())
        ghosts[name] = rc == 1 and ghost.count == 0 and not ghost.valid
    fail_lines = records(fail_out)
    checks["failed_enrollment_writes_ghost_and_FAIL"] = all(ghosts.values()) and fail_lines is not None \
        and all(line.split()[-1] == "FAIL" for line in fail_lines)
    notes["ghost_cases"] = ghosts

    # matching
    match_out = work / "match output.txt"
    rc_g, _ = run(match, t_tif, t_bmp, match_out)
    rc_ghost, _ = run(match, t_tif, work / "ghost corrupt.sctv", match_out)
    bad_template = work / "bad template.sctv"
    bad_template.write_bytes(b"SCTV" + os.urandom(100))
    rc_bad, _ = run(match, t_tif, bad_template, match_out)
    rc_missing, _ = run(match, t_tif, work / "missing.sctv", match_out)
    mlines = records(match_out)
    fields = [line.split() for line in mlines] if mlines else []
    checks["match_record_format"] = len(fields) == 4 and all(len(f[-1].split(".")[1]) == 6 for f in fields)
    checks["self_match_scores_high"] = rc_g == 0 and fields[0][-2] == "OK" and float(fields[0][-1]) > 0.9
    checks["ghost_comparison_scores_zero"] = rc_ghost == 0 and fields[1][-2:] == ["OK", "0.000000"]
    checks["malformed_or_missing_template_FAIL"] = rc_bad == 1 and rc_missing == 1 \
        and fields[2][-2:] == ["FAIL", "0.000000"] and fields[3][-2:] == ["FAIL", "0.000000"]

    # concurrency, timing and leftovers over 48 images (four per database)
    sample = [DATA / e / f"DB{d}_B" / f"{f}_{i}.tif" for e in ("fvc2000", "fvc2002", "fvc2004") for d in range(1, 5)
              for f, i in ((101, 1), (101, 2), (102, 1), (103, 3))]
    conc_out = work / "concurrent enroll.txt"
    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(lambda k: run(enroll, sample[k], work / f"c{k}.sctv", conc_out), range(len(sample))))
    clines = records(conc_out)
    checks["concurrent_enroll_records_intact"] = clines is not None and len(clines) == len(sample) \
        and all(line.split()[-1] in ("OK", "FAIL") for line in clines)
    serial = [run(enroll, s, work / f"s{k}.sctv", work / "serial enroll.txt")[1] for k, s in enumerate(sample)]
    checks["concurrent_equals_serial_templates"] = all(
        (work / f"c{k}.sctv").read_bytes() == (work / f"s{k}.sctv").read_bytes() for k in range(len(sample)))
    pairs = [(work / f"s{a}.sctv", work / f"s{b}.sctv") for a in range(0, 48, 4) for b in range(48) if a != b][:240]
    mtimes = [run(match, a, b, work / "serial match.txt")[1] for a, b in pairs]
    conc_match = work / "concurrent match.txt"
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda p: run(match, p[0], p[1], conc_match), pairs))
    serial_lines = sorted(records(work / "serial match.txt"))
    checks["concurrent_match_equals_serial"] = sorted(records(conc_match)) == serial_lines
    leftovers = [p.name for p in work.iterdir() if p.name.startswith(".sctc")]
    temp = Path(os.environ.get("TEMP", "."))
    leftovers += [p.name for p in temp.glob(".sctc-mindtct-*")]
    checks["no_leftover_working_files"] = not leftovers
    checks["enroll_within_5s"] = max(serial) < 5.0
    checks["match_within_3s"] = max(mtimes) < 3.0
    notes["enroll_seconds"] = {"calls": len(serial), "mean": statistics.mean(serial), "max": max(serial)}
    notes["match_seconds"] = {"calls": len(mtimes), "mean": statistics.mean(mtimes), "max": max(mtimes)}

    # replaced MINDTCT is refused
    tampered = qa / "tampered"
    tampered.mkdir()
    shutil.copyfile(enroll, tampered / "enroll.exe")
    (tampered / "mindtct.exe").write_bytes((args.build / "mindtct.exe").read_bytes() + b"\x00")
    rc_t, _ = run(tampered / "enroll.exe", image, work / "tampered.sctv", work / "tampered.txt")
    checks["replaced_mindtct_refused"] = rc_t == 1 and decode_template((work / "tampered.sctv").read_bytes()).count == 0

    # template sizes over the 960 parity templates, when present
    parity = ROOT / "build" / "fvc_parity" / "c"
    sizes = [p.stat().st_size for p in parity.rglob("*.sctv")] if parity.exists() else []
    if sizes:
        notes["template_bytes"] = {"templates": len(sizes), "mean": statistics.mean(sizes), "max": max(sizes)}
        # worst case for matching: all ordered pairs of the ten largest templates
        largest = sorted(parity.rglob("*.sctv"), key=lambda p: p.stat().st_size, reverse=True)[:10]
        worst = [run(match, a, b, work / "worst case match.txt")[1] for a in largest for b in largest if a != b]
        checks["largest_templates_match_within_3s"] = max(worst) < 3.0
        notes["match_seconds_largest_templates"] = {
            "calls": len(worst), "minutiae": [decode_template(p.read_bytes()).count for p in largest],
            "mean": statistics.mean(worst), "max": max(worst)}
    report = {"passed": all(checks.values()), "checks": checks, "notes": notes,
              "programs": json.loads((args.build / "BUILD_INFO.json").read_text(encoding="utf-8"))["binaries"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "contract_qa.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "programs"}, indent=1))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
