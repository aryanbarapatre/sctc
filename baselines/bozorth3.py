"""Baseline B3: NIST NBIS BOZORTH3 on the same MINDTCT minutiae (verification only).

For every image, MINDTCT writes its ``.xyt`` file; BOZORTH3 then scores the dense
protocol of each database (280 genuine and 2,880 impostor comparisons, impressions
i < j and every cross-finger pair) with its default settings (at most 150 minutiae,
score 0 below 10 minutiae).  Scores are raw BOZORTH3 match scores; EER and the FVC
operating points are scale-free, so no normalisation is applied.

Usage: python baselines/bozorth3.py [dataset_id ...]
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "experiments")]

from common import BOZORTH3, DATA_ROOT, MINDTCT, RESULTS, WORKERS, write_json  # noqa: E402
from sctc.dataset import admit_all, dense_pairs  # noqa: E402
from sctc.identity import sha256_file  # noqa: E402
from sctc.metrics import fvc_eer, operating_points  # noqa: E402

OUT = RESULTS / "baselines" / "bozorth3"


def _xyt_job(job):
    image, target = job
    target = Path(target)
    if target.exists():
        return str(target)
    with tempfile.TemporaryDirectory(prefix="sctc_b3_") as tmp:
        base = Path(tmp) / "out"
        proc = subprocess.run([str(MINDTCT), image, str(base)], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            from PIL import Image
            jpeg = Path(tmp) / "converted.jpg"
            with Image.open(image) as handle:
                handle.convert("L").save(jpeg, format="JPEG", quality=100, subsampling=0)
            proc = subprocess.run([str(MINDTCT), str(jpeg), str(base)], capture_output=True, text=True, check=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base.with_suffix(".xyt").read_bytes())
    return str(target)


def _score_job(job):
    dataset_id, pairs = job
    folder = OUT / "xyt" / dataset_id
    with tempfile.TemporaryDirectory(prefix="sctc_b3m_") as tmp:
        mates = Path(tmp) / "mates.lis"
        mates.write_text("".join(f"{folder / (a + '.xyt')}\n{folder / (b + '.xyt')}\n" for a, b, _ in pairs))
        proc = subprocess.run([str(BOZORTH3), "-A", "outfmt=s", "-M", str(mates)], capture_output=True, text=True,
                              check=True)
    scores = [float(x) for x in proc.stdout.split()]
    if len(scores) != len(pairs):
        raise RuntimeError("BOZORTH3 returned an unexpected number of scores")
    return dataset_id, [(a, b, g, s) for (a, b, g), s in zip(pairs, scores)]


def main(datasets=None):
    admitted = [d for d in admit_all(DATA_ROOT) if not datasets or d.dataset_id in datasets]
    jobs = [(str(i.path), str(OUT / "xyt" / d.dataset_id / f"{i.stem}.xyt")) for d in admitted for i in d.images]
    with ProcessPoolExecutor(WORKERS) as pool:
        list(pool.map(_xyt_job, jobs, chunksize=4))
        score_jobs = []
        for d in admitted:
            pairs = dense_pairs(d)
            score_jobs += [(d.dataset_id, pairs[c::8]) for c in range(8)]
        rows: dict = {}
        for dataset_id, part in pool.map(_score_job, score_jobs):
            rows.setdefault(dataset_id, []).extend(part)
    summary = {}
    for dataset_id, values in rows.items():
        genuine = [s for _, _, g, s in values if g]
        impostor = [s for _, _, g, s in values if not g]
        summary[dataset_id] = {"dense_eer": fvc_eer(genuine, impostor)["eer"],
                               "operating_points": operating_points(genuine, impostor),
                               "genuine": len(genuine), "impostor": len(impostor)}
        write_json(OUT / f"{dataset_id}.json", {"dataset_id": dataset_id, "rows": sorted(values)})
    write_json(OUT / "summary.json", {"bozorth3_sha256": sha256_file(BOZORTH3), "mindtct_sha256": sha256_file(MINDTCT),
                                      "databases": summary})
    return summary


if __name__ == "__main__":
    print(main(sys.argv[1:] or None))
