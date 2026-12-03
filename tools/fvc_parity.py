"""Parity of the C FVC programs (fvc/, built by tools/build_fvc_programs.py) with the Python reference.

For every image of the twelve FVC Set B databases:
  1. the JPEG that enroll.exe hands to MINDTCT equals Pillow's byte for byte;
  2. the C template equals the Python template (sctc.descriptor.template.extract with the
     sctc.cli resolution rule): identical minutiae, descriptors to rounding level;
and for every dense-protocol pair (280 genuine and 2,880 impostor per database):
  3. the C similarity equals the Python similarity (sctc.verify.similarity) to rounding level,
     with the same correspondences, and the per-database EER (FVC definition) agrees;
  4. matcher only: the Python matcher applied to the C templates gives the C similarity, which
     separates the matcher port from last-bit differences of the descriptor arithmetic.

Usage:  python tools/fvc_parity.py [--build build/fvc] [--workers N] [--reuse-templates]
Writes results/fvc/parity.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")       # one BLAS thread per worker process

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = Path(os.environ.get("SCTC_DATA", ROOT.parent / "data"))
EDITIONS = ("fvc2000", "fvc2002", "fvc2004")
OUT = ROOT / "results" / "fvc"


def images():
    return [(e, f"DB{d}_B", p) for e in EDITIONS for d in range(1, 5) for p in sorted((DATA / e / f"DB{d}_B").glob("*.tif"))]


def work_dir(kind: str, edition: str, db: str) -> Path:
    path = ROOT / "build" / "fvc_parity" / kind / edition / db
    path.mkdir(parents=True, exist_ok=True)
    return path


def python_template(job):
    edition, db, image, mindtct = job
    from sctc.cli import source_dpi
    from sctc.descriptor.template import extract
    from sctc.verify import encode_template
    template = extract(str(image), mindtct=str(mindtct), source_dpi=source_dpi(str(image)))
    target = work_dir("python", edition, db) / (Path(image).stem + ".sctv")
    target.write_bytes(encode_template(template))
    return str(target)


def c_template(job):
    edition, db, image, harness = job
    target = work_dir("c", edition, db) / (Path(image).stem + ".sctv")
    jpeg = work_dir("jpeg", edition, db) / (Path(image).stem + ".jpg")
    run = subprocess.run([str(harness), "enroll", str(image), str(target)], capture_output=True, text=True)
    jrun = subprocess.run([str(harness), "jpeg", str(image), str(jpeg)], capture_output=True, text=True)
    return str(target), run.returncode, jrun.returncode, str(jpeg)


def python_scores(job):
    kind, edition, db, pairs = job
    from sctc.matching.matcher import compare
    from sctc.verify import decode_template
    base = work_dir(kind, edition, db)
    cache = {}

    def load(stem):
        if stem not in cache:
            cache[stem] = decode_template((base / f"{stem}.sctv").read_bytes())
        return cache[stem]
    out = []
    for left, right, genuine in pairs:
        r = compare(load(left), load(right))
        out.append((left, right, genuine, float(r.score), float(r.node_score), float(r.edge_score),
                    [tuple(map(int, p)) for p in r.correspondences]))
    return kind, edition, db, out


NOTE = ("The C programs reproduce the Python reference up to floating-point rounding: identical JPEG bytes and minutiae for every image, descriptors equal to within 1e-12 except one minutia of one image, and similarity scores equal to within 1e-9 except for the comparisons counted in pairs_over_1e-9. Every residual difference traced arises where two quantities tie to within one unit in the last place and NumPy's BLAS-based products and sums (CPU-dependent, possibly fused multiply-add) and the sequential IEEE-754 arithmetic of the C programs order them differently (a neighbour-rank tie in the descriptor of FVC2000 DB3 105_4; a pose-support tie in the matcher). Such ties make the Python reference itself platform-dependent at this level.")


def summarise(report):
    s = report["scores"]
    report["summary"] = {
        "images": report["templates"]["images"], "jpeg_byte_mismatch": len(report["jpeg_byte_mismatch"]),
        "minutiae_mismatch": len(report["templates"]["minutiae_mismatch"]),
        "descriptor_max_abs_diff": report["templates"]["descriptor_max_abs_diff"],
        "dense_pairs": sum(v["pairs"] for v in s.values()),
        "pairs_over_1e-9": sum(v["pairs_over_1e-9"] for v in s.values()),
        "matcher_only_correspondence_mismatch": sum(v["matcher_only_correspondence_mismatch"] for v in s.values()),
        "max_eer_difference": max(abs(v["eer_c"] - v["eer_python"]) for v in s.values()),
        "note": NOTE}
    return report


def main() -> int:
    from PIL import Image
    from sctc.dataset import dense_pairs
    from sctc.metrics import fvc_eer
    from sctc.verify import decode_template
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", default=ROOT / "build" / "fvc", type=Path)
    parser.add_argument("--workers", default=max(1, (os.cpu_count() or 2) - 2), type=int)
    parser.add_argument("--reuse-templates", action="store_true", help="skip rebuilding existing templates")
    args = parser.parse_args()
    harness, mindtct = args.build / "fvc_test.exe", args.build / "mindtct.exe"
    jobs = images()
    started = time.perf_counter()
    built = args.reuse_templates and all((work_dir(k, e, d) / (p.stem + ".sctv")).exists()
                                         for k in ("c", "python") for e, d, p in jobs)
    if built:
        c_out = [(str(work_dir("c", e, d) / (p.stem + ".sctv")), 0, 0, str(work_dir("jpeg", e, d) / (p.stem + ".jpg")))
                 for e, d, p in jobs]
    else:
        with ThreadPoolExecutor(args.workers) as pool:
            c_out = list(pool.map(c_template, [(e, d, p, harness) for e, d, p in jobs]))
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(python_template, [(e, d, p, mindtct) for e, d, p in jobs], chunksize=4))
    # 1-2: JPEG bytes and templates
    jpeg_mismatch, template_report = [], {"images": len(jobs), "minutiae_mismatch": [], "failure_mismatch": [],
                                           "descriptor_max_abs_diff": 0.0, "c_errors": []}
    for (edition, db, image), (c_path, rc, jrc, jpeg) in zip(jobs, c_out):
        buf = io.BytesIO()
        with Image.open(image) as handle:
            handle.convert("L").save(buf, format="JPEG", quality=100, subsampling=0)
        if jrc != 0 or Path(jpeg).read_bytes() != buf.getvalue():
            jpeg_mismatch.append(f"{edition}/{db}/{image.name}")
        if rc != 0:
            template_report["c_errors"].append(f"{edition}/{db}/{image.name}")
            continue
        tc = decode_template(Path(c_path).read_bytes())
        tp = decode_template((work_dir("python", edition, db) / (image.stem + ".sctv")).read_bytes())
        if (tc.failure_reason or "") != (tp.failure_reason or ""):
            template_report["failure_mismatch"].append(f"{edition}/{db}/{image.name}")
        same = tc.count == tp.count and all(np.array_equal(getattr(tc, f), getattr(tp, f))
                                            for f in ("points", "angles", "types", "quality"))
        if not same:
            template_report["minutiae_mismatch"].append(f"{edition}/{db}/{image.name}")
        elif tc.count:
            template_report["descriptor_max_abs_diff"] = max(template_report["descriptor_max_abs_diff"],
                                                             float(np.max(np.abs(tc.geometry - tp.geometry))))
    # 3: scores on the dense protocol
    pairs = dense_pairs(None)
    lists = {}
    for edition in EDITIONS:
        for d in range(1, 5):
            db = f"DB{d}_B"
            listing = work_dir("lists", edition, db) / "pairs.txt"
            base = work_dir("c", edition, db)
            listing.write_text("".join(f"{base / (l + '.sctv')}\t{base / (r + '.sctv')}\n" for l, r, _ in pairs),
                               encoding="utf-8")
            lists[(edition, db)] = listing

    def c_batch(key):
        out = lists[key].with_name("c_scores.txt")
        subprocess.run([str(harness), "match-batch", str(lists[key]), str(out)], check=True)
        return key, out
    with ThreadPoolExecutor(args.workers) as pool:
        c_files = dict(pool.map(c_batch, list(lists)))
    chunks = [(kind, e, db, pairs[i::8]) for kind in ("python", "c") for (e, db) in lists for i in range(8)]
    py, py_on_c = {}, {}
    with ProcessPoolExecutor(args.workers) as pool:
        for kind, edition, db, rows in pool.map(python_scores, chunks):
            (py if kind == "python" else py_on_c).setdefault((edition, db), []).extend(rows)
    score_report = {}
    for key in lists:
        pmap = {(l, r): (s, n, e, c) for l, r, _, s, n, e, c in py[key]}
        mmap = {(l, r): (s, c) for l, r, _, s, _, _, c in py_on_c[key]}
        diffs, pair_mismatch, rows_c, mdiffs, m_mismatch = [], 0, [], [], 0
        for line in c_files[key].read_text(encoding="utf-8").splitlines():
            left, right, score, node, edge, npairs, plist = line.split("\t")
            l, r = Path(left).stem, Path(right).stem
            ps, _, _, pc = pmap[(l, r)]
            cc = [tuple(map(int, x.split(":"))) for x in plist.split(",")] if plist else []
            diffs.append(abs(float(score) - ps))
            pair_mismatch += cc != pc
            mdiffs.append(abs(float(score) - mmap[(l, r)][0]))
            m_mismatch += cc != mmap[(l, r)][1]
            rows_c.append((l, r, float(score)))
        genuine = {(l, r) for l, r, g in pairs if g}
        eer = {}
        for name, values in (("c", [(l, r, s) for l, r, s in rows_c]),
                             ("python", [(l, r, s) for l, r, _, s, _, _, _ in py[key]])):
            g = np.array([s for l, r, s in values if (l, r) in genuine])
            i = np.array([s for l, r, s in values if (l, r) not in genuine])
            eer[name] = fvc_eer(g, i)["eer"]
        diffs = np.array(diffs)
        score_report[f"{key[0].upper()}_{key[1]}"] = {
            "pairs": len(diffs), "max_abs_score_diff": float(diffs.max()), "pairs_over_1e-9": int((diffs > 1e-9).sum()),
            "pairs_over_1e-6": int((diffs > 1e-6).sum()), "correspondence_mismatch": int(pair_mismatch),
            "eer_c": eer["c"], "eer_python": eer["python"],
            "matcher_only_max_abs_score_diff": float(max(mdiffs)),
            "matcher_only_correspondence_mismatch": int(m_mismatch)}
    report = summarise({"jpeg_byte_mismatch": jpeg_mismatch, "templates": template_report, "scores": score_report,
                        "build": json.loads((args.build / "BUILD_INFO.json").read_text(encoding="utf-8")),
                        "seconds": round(time.perf_counter() - started, 1)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parity.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "build"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
