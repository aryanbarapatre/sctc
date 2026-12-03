"""Reference run of the release package: union references, matches, fold models and protected outcomes.

Writes results/reference/{references,matches,models,arms}/<dataset>.* and results/reference/summary.json.
Calibration is leave-one-database-out within edition.  Protected outcomes use the real Reed--Solomon decoder.

Usage: python experiments/reference_pipeline.py <stage> [...] [--databases FVC2000_DB1_B ...]
Stages: references matches calibrate arms
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import pickle
import sys
import time

import numpy as np

from common import (APP_ID, RESULTS, WORKERS, edition_of, load_template, match_from_dict, match_to_dict, read_json,
                    record_material, write_json)
from sctc.identity import runtime_identity

OUT = RESULTS / "reference"
FINGERS = tuple(range(101, 111))
PROBES = (4, 5, 6, 7, 8)
DESIGN = tuple(f"{e}_DB{d}_B" for e in ("FVC2000", "FVC2002") for d in range(1, 5))


def _reference_job(job):
    dataset_id, finger = job
    from sctc.enrollment.union import EnrollmentError, build_union_reference
    try:
        return dataset_id, finger, build_union_reference([load_template(dataset_id, f"{finger}_{i}") for i in (1, 2, 3)]), None
    except EnrollmentError as exc:
        return dataset_id, finger, None, str(exc)


def stage_references(pool, databases):
    out = {}
    for d, f, reference, failure in pool.map(_reference_job, [(d, f) for d in databases for f in FINGERS]):
        out.setdefault(d, {})[f] = (reference, failure)
    for d, refs in out.items():
        (OUT / "references").mkdir(parents=True, exist_ok=True)
        (OUT / "references" / f"{d}.pkl").write_bytes(pickle.dumps(refs))
    return {"failures": [[d, f, x[1]] for d, r in out.items() for f, x in r.items() if x[1]]}


def references(d):
    return pickle.loads((OUT / "references" / f"{d}.pkl").read_bytes())


def _match_job(job):
    d, finger = job
    from sctc.matching.matcher import compare
    reference, _ = references(d)[finger]
    if reference is None:
        return d, finger, None
    return d, finger, {f"{pf}_{i}": match_to_dict(compare(reference.template, load_template(d, f"{pf}_{i}")))
                       for pf in FINGERS for i in PROBES}


def stage_matches(pool, databases):
    out = {}
    for d, f, value in pool.map(_match_job, [(d, f) for d in databases for f in FINGERS]):
        out.setdefault(d, {})[str(f)] = value
    for d, value in out.items():
        write_json(OUT / "matches" / f"{d}.json", value)
    return {"databases": len(out)}


def _training(d):
    from sctc.calibration import TrainingRecord
    refs, ms = references(d), read_json(OUT / "matches" / f"{d}.json")
    out = []
    for f in FINGERS:
        reference, _ = refs[f]
        if reference is None:
            continue
        attempts = [(load_template(d, f"{f}_{i}"), match_from_dict(ms[str(f)][f"{f}_{i}"])) for i in PROBES]
        out.append(TrainingRecord(f"{d}/{f}", reference, attempts, record_material(d, f, "calibration")))
    return out


def _calibration_job(job):
    name, training = job
    from sctc.calibration import fit_model
    descriptors = np.vstack([load_template(d, f"{f}_{i}").descriptor for d in training for f in FINGERS
                             for i in range(1, 9) if load_template(d, f"{f}_{i}").valid])
    return name, fit_model(name, training, descriptors, [r for d in training for r in _training(d)]).to_dict()


def stage_calibrate(pool, databases):
    jobs = [(f"fold_{d}", tuple(x for x in databases if edition_of(x) == edition_of(d) and x != d)) for d in databases]
    for name, model in pool.map(_calibration_job, jobs):
        write_json(OUT / "models" / f"{name}.json", model)
    return {"models": len(jobs)}


def _arms_job(d):
    from sctc.enrollment.union import EnrollmentError
    from sctc.model import Model
    from sctc.protect import enroll_reference, gate_passed, open_record, recover_with_match
    model = Model.from_dict(read_json(OUT / "models" / f"fold_{d}.json"))
    refs, ms = references(d), read_json(OUT / "matches" / f"{d}.json")
    rows, records = [], []
    for f in FINGERS:
        reference, failure = refs[f]
        material = record_material(d, f, "evaluation")
        enrollment = None
        if reference is not None:
            try:
                t0 = time.perf_counter()
                enrollment = enroll_reference(reference, material["app_key"], APP_ID, model, salt=material["salt"],
                                              nonce=material["nonce"], revocation_nonce=material["revocation_nonce"],
                                              secret=material["secret"])
                enroll_seconds = time.perf_counter() - t0
            except EnrollmentError as exc:
                failure = str(exc)
        records.append({"finger": f, "enrolled": enrollment is not None, "failure": failure,
                        "n": enrollment.diagnostics["n"] if enrollment else None,
                        "predicted": enrollment.diagnostics["predicted_success"] if enrollment else None,
                        "record_bytes": len(enrollment.record) if enrollment else None,
                        "seconds_coding": enroll_seconds if enrollment else None})
        parts = open_record(enrollment.record, material["app_key"], APP_ID, model) if enrollment else None
        for pf in FINGERS:
            for imp in PROBES:
                stem = f"{pf}_{imp}"
                row = {"db": d, "finger": f, "probe": stem, "genuine": pf == f, "enrolled": enrollment is not None}
                if enrollment is None:
                    row.update({"gate": False, "success": False, "code_only": False})
                    rows.append(row)
                    continue
                match = match_from_dict(ms[str(f)][stem])
                t0 = time.perf_counter()
                result = recover_with_match(parts, load_template(d, stem), match, APP_ID, model, enforce_gate=False)
                seconds = time.perf_counter() - t0
                if result.accepted and result.final_key != enrollment.final_key:
                    raise RuntimeError("verified secret produced a different released key")
                gate = gate_passed(match)
                row.update({"gate": bool(gate), "score": float(match.score), "success": bool(gate and result.accepted),
                            "code_only": bool(result.accepted), "seconds_decoding": seconds})
                rows.append(row)
    write_json(OUT / "arms" / f"{d}.json", {"rows": rows, "records": records})
    return rows


def stage_arms(pool, databases):
    rows = [r for part in pool.map(_arms_job, databases) for r in part]
    gen = [r for r in rows if r["genuine"]]
    imp = [r for r in rows if not r["genuine"]]
    return {"genuine_release": [sum(r["success"] for r in gen), len(gen)],
            "gate_passing_genuine_release": [sum(r["success"] for r in gen if r["gate"]), sum(r["gate"] for r in gen)],
            "code_only_impostor": [sum(r["code_only"] for r in imp if r["enrolled"]), sum(r["enrolled"] for r in imp)],
            "gate_on_impostor": [sum(r["success"] for r in imp), len(imp)]}


STAGES = {"references": stage_references, "matches": stage_matches, "calibrate": stage_calibrate, "arms": stage_arms}

if __name__ == "__main__":
    args = sys.argv[1:]
    databases = DESIGN
    if "--databases" in args:
        databases = tuple(args[args.index("--databases") + 1:])
        args = args[:args.index("--databases")]
    summary_path = OUT / "summary.json"
    summary = read_json(summary_path) if summary_path.exists() else {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for stage in args:
            t0 = time.perf_counter()
            summary[stage] = STAGES[stage](pool, databases) | {"seconds": round(time.perf_counter() - t0, 1)}
            print(stage, json.dumps(summary[stage])[:500], flush=True)
            summary["identity"] = runtime_identity(check_pins=True)
            write_json(summary_path, summary)
