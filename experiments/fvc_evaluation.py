"""FVC Set B evaluation (PREREGISTRATION.md): all twelve databases, four enrollment triplets.

For every database and triplet: union references from the triplet's impressions, matches against the other five
impressions of every finger, leave-one-database-out calibration within edition, and protected outcomes for SCTC
(real Reed--Solomon decoding), B0 (matcher only), B1, B2 and the coding ablations.  The descriptor and reference
ablations (hard descriptor, multi-observation tracks only) run on triplet (1, 2, 3).  Dense verification
(280 genuine and 2,880 impostor comparisons per database) scores the SCTC matcher; BOZORTH3 scores come from
baselines/bozorth3.py.

Usage: python experiments/fvc_evaluation.py <stage> [...] | all
Stages: admit templates_hard references matches calibrate protected verification analyse
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import pickle
import sys
import time

import numpy as np

from common import (APP_ID, BOZORTH3, DATA_ROOT, MINDTCT, RESULTS, WORKERS, edition_of, load_template,
                    match_from_dict, match_to_dict, read_json, record_material, template_path, template_to_bytes,
                    write_json)
from sctc.identity import runtime_identity, sha256_file

OUT = RESULTS / "evaluation"
EDITIONS = ("FVC2000", "FVC2002", "FVC2004")
DATABASES = tuple(f"{e}_DB{d}_B" for e in EDITIONS for d in range(1, 5))
PRIMARY_EDITION = "FVC2004"
FINGERS = tuple(range(101, 111))
TRIPLETS = ((1, 2, 3), (4, 5, 6), (1, 4, 7), (2, 5, 8))
PIPELINES = {"primary": ("rch", True), "hard": ("hard", True), "tracks": ("rch", False)}
SCHEMES = {"primary": ("SCTC", "B0", "B1", "B2", "fixed48", "single_hard"), "hard": ("SCTC",), "tracks": ("SCTC",)}
FRONTIER_K = (16, 24, 32, 40, 48)
SEED = 20261118
MARGINS = {"H1": 0.10, "H2": -0.10, "H3": 0.001, "H4": 0.01}


def tname(triplet) -> str:
    return "".join(str(i) for i in triplet)


def probes_of(triplet):
    return tuple(i for i in range(1, 9) if i not in triplet)


def jobs_for(pipeline):
    triplets = TRIPLETS if pipeline == "primary" else (TRIPLETS[0],)
    return [(d, t) for d in DATABASES for t in triplets]


# ============================================================================ admission and templates
def stage_admit(pool=None):
    """Fail closed unless every database matches the manifest the cached templates were built from."""
    from sctc.dataset import admit_all
    manifest = {d["dataset_id"]: d for d in read_json(RESULTS / "templates" / "manifest.json")["datasets"]}
    admitted = {d.dataset_id: d for d in admit_all(DATA_ROOT)}
    for dataset_id, d in admitted.items():
        if d.decoded_digest != manifest[dataset_id]["decoded_digest"] or d.dpi != manifest[dataset_id]["dpi"]:
            raise RuntimeError(f"{dataset_id} does not match the template manifest")
    value = {d: {"decoded_digest": admitted[d].decoded_digest, "dpi": admitted[d].dpi, "size": list(admitted[d].size)}
             for d in DATABASES}
    write_json(OUT / "admission.json", value)
    return {"databases": len(value)}


def _hard_template_job(job):
    dataset_id, stem, path, dpi = job
    target = template_path(dataset_id, stem, "hard")
    if target.exists():
        return
    from sctc.descriptor.template import extract
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(template_to_bytes(extract(path, mindtct=str(MINDTCT), source_dpi=dpi, envelope=True,
                                                 atom_radius=0.0)))


def stage_templates_hard(pool):
    from sctc.dataset import admit_all
    jobs = [(d.dataset_id, i.stem, str(i.path), d.dpi) for d in admit_all(DATA_ROOT) for i in d.images]
    list(pool.map(_hard_template_job, jobs, chunksize=4))
    return {"templates": len(jobs)}


# ============================================================================ references and matches
def _path(kind, pipeline, d, triplet, suffix="pkl"):
    return OUT / kind / pipeline / f"{d}_{tname(triplet)}.{suffix}"


def _reference_job(job):
    pipeline, d, triplet = job
    variant, singletons = PIPELINES[pipeline]
    from sctc.enrollment.union import EnrollmentError, build_union_reference
    out = {}
    for f in FINGERS:
        try:
            out[f] = (build_union_reference([load_template(d, f"{f}_{i}", variant) for i in triplet],
                                            singletons=singletons), None)
        except EnrollmentError as exc:
            out[f] = (None, str(exc))
    path = _path("references", pipeline, d, triplet)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return sum(1 for v in out.values() if v[0] is None)


def stage_references(pool):
    jobs = [(p, d, t) for p in PIPELINES for d, t in jobs_for(p)]
    return {"failures": int(sum(pool.map(_reference_job, jobs)))}


def references(pipeline, d, triplet):
    return pickle.loads(_path("references", pipeline, d, triplet).read_bytes())


def _match_job(job):
    pipeline, d, triplet, finger = job
    variant, _ = PIPELINES[pipeline]
    from sctc.matching.matcher import compare
    reference, _ = references(pipeline, d, triplet)[finger]
    if reference is None:
        return job, None
    return job, {f"{pf}_{i}": match_to_dict(compare(reference.template, load_template(d, f"{pf}_{i}", variant)))
                 for pf in FINGERS for i in probes_of(triplet)}


def stage_matches(pool):
    jobs = [(p, d, t, f) for p in PIPELINES for d, t in jobs_for(p) for f in FINGERS]
    found: dict = {}
    for (p, d, t, f), value in pool.map(_match_job, jobs):
        found.setdefault((p, d, t), {})[f] = value
    for (p, d, t), value in found.items():
        path = _path("matches", p, d, t)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(value))
    return {"matches": sum(len(v) for x in found.values() for v in x.values() if v)}


def matches(pipeline, d, triplet):
    return pickle.loads(_path("matches", pipeline, d, triplet).read_bytes())


# ============================================================================ calibration (leave one database out)
def _calibrate_job(job):
    pipeline, d, triplet = job
    variant, _ = PIPELINES[pipeline]
    from sctc.calibration import TrainingRecord, fit_model
    training = tuple(x for x in DATABASES if edition_of(x) == edition_of(d) and x != d)
    descriptors = np.vstack([load_template(t, f"{f}_{i}", variant).descriptor for t in training for f in FINGERS
                             for i in range(1, 9) if load_template(t, f"{f}_{i}", variant).valid])
    records = []
    for t in training:
        refs, found = references(pipeline, t, triplet), matches(pipeline, t, triplet)
        for f in FINGERS:
            reference, _ = refs[f]
            if reference is None:
                continue
            attempts = [(load_template(t, f"{f}_{i}", variant), match_from_dict(found[f][f"{f}_{i}"]))
                        for i in probes_of(triplet)]
            records.append(TrainingRecord(f"{t}/{f}", reference, attempts, record_material(t, f, f"calibration-{tname(triplet)}")))
    model = fit_model(f"fold-{d}-{tname(triplet)}-{pipeline}", training, descriptors, records)
    path = _path("models", pipeline, d, triplet, "json")
    write_json(path, model.to_dict())
    return d not in model.training_datasets


def stage_calibrate(pool):
    jobs = [(p, d, t) for p in PIPELINES for d, t in jobs_for(p)]
    return {"models": len(jobs), "S3_test_database_excluded": all(pool.map(_calibrate_job, jobs))}


# ============================================================================ protected outcomes
def _symbol_statistics(result, enrolled: bytes):
    """Read/retained counts, S at attempt 0 and the exact release decision for each k of the frontier."""
    from evaluate import fast_release
    n = len(enrolled)
    values = result.values
    if not values:
        return None
    erased = np.zeros(n, bool)
    erased[list(result.erased)] = True
    missing = np.array([r == "missing_entry" for r in result.reasons])
    correct = np.array([values[p] == enrolled[p] for p in range(n)])
    eps = np.nan_to_num(np.array(result.eps, float), nan=0.0)
    retained = ~erased
    return {"n": n, "read": int((~missing).sum()), "read_correct": int((correct & ~missing).sum()),
            "retained": int(retained.sum()), "retained_correct": int((correct & retained).sum()),
            "S": int((correct & retained).sum() - (~correct & retained).sum()),
            "frontier": [bool(n > k and fast_release(correct, erased, eps, n, k=k)) for k in FRONTIER_K]}


def _protected_job(job):
    pipeline, d, triplet = job
    variant, _ = PIPELINES[pipeline]
    from baselines.coded import SCHEMES as CODED, enroll_scheme, recover_scheme
    from sctc.enrollment.union import EnrollmentError
    from sctc.model import Model
    from sctc.protect import enroll_reference, gate_passed, open_record, recover_with_match
    from sctc.record import Header
    model = Model.from_dict(read_json(_path("models", pipeline, d, triplet, "json")))
    refs, found = references(pipeline, d, triplet), matches(pipeline, d, triplet)
    rows, records = [], []
    for f in FINGERS:
        reference, failure = refs[f]
        material = record_material(d, f, f"evaluation-{tname(triplet)}")
        info = {"db": d, "triplet": tname(triplet), "finger": f, "failure": failure}
        states = {}
        if reference is not None:
            try:
                t0 = time.perf_counter()
                enrollment = enroll_reference(reference, material["app_key"], APP_ID, model, salt=material["salt"],
                                              nonce=material["nonce"], revocation_nonce=material["revocation_nonce"],
                                              secret=material["secret"])
                header, size = Header.decode(enrollment.record)
                info.update({"seconds_coding": time.perf_counter() - t0, "record_bytes": len(enrollment.record),
                             "n": enrollment.diagnostics["n"], "entries": reference.count,
                             "predicted": enrollment.diagnostics["predicted_success"],
                             "header_fields": sorted(vars(header)),
                             "symbols_in_header": enrollment.diagnostics["enrolled_symbols"] in enrollment.record[:size]})
                states["SCTC"] = (enrollment, open_record(enrollment.record, material["app_key"], APP_ID, model))
            except EnrollmentError as exc:
                info["failure"] = str(exc)
            for scheme in SCHEMES[pipeline]:
                if scheme in CODED:
                    states[scheme] = enroll_scheme(CODED[scheme], reference, material, APP_ID, model)
                    info[f"{scheme}_enrolled"] = states[scheme] is not None
        records.append(info)
        for pf in FINGERS:
            for i in probes_of(triplet):
                stem = f"{pf}_{i}"
                row = {"db": d, "triplet": tname(triplet), "finger": f, "probe": stem, "genuine": pf == f,
                       "reference": reference is not None}
                if reference is None:
                    row.update({"gate": False, "score": 0.0, "stage": "enrollment",
                                **{s: False for s in SCHEMES[pipeline]},
                                **{f"{s}_code_only": False for s in SCHEMES[pipeline]}})
                    rows.append(row)
                    continue
                match = match_from_dict(found[f][stem])
                probe = load_template(d, stem, variant)
                gate = bool(gate_passed(match))
                row.update({"gate": gate, "score": float(match.score), "matched": int(match.matched_count)})
                for scheme in SCHEMES[pipeline]:
                    if scheme == "B0":
                        ok = True
                    elif scheme == "SCTC":
                        if "SCTC" not in states:
                            ok = False
                        else:
                            enrollment, parts = states["SCTC"]
                            t0 = time.perf_counter()
                            result = recover_with_match(parts, probe, match, APP_ID, model, enforce_gate=False)
                            row["seconds_decoding"] = time.perf_counter() - t0
                            if result.accepted and result.final_key != enrollment.final_key:
                                raise RuntimeError("verified secret produced a different released key")
                            ok = bool(result.accepted)
                            row["symbols"] = _symbol_statistics(result, enrollment.diagnostics["enrolled_symbols"])
                    else:
                        state = states.get(scheme)
                        ok = state is not None and recover_scheme(CODED[scheme], state, reference, probe, match, model)
                    row[scheme] = bool(gate and ok)
                    row[f"{scheme}_code_only"] = bool(ok)
                row["stage"] = ("enrollment" if "SCTC" not in states else "accepted" if row["SCTC"]
                                else "gate" if not gate else "decoder")
                rows.append(row)
    return pipeline, rows, records


def stage_protected(pool):
    out = {}
    for pipeline in PIPELINES:
        rows, records = [], []
        for _, r, rec in pool.map(_protected_job, [(pipeline, d, t) for d, t in jobs_for(pipeline)]):
            rows += r
            records += rec
        write_json(OUT / f"protected_{pipeline}.json", {"rows": rows, "records": records})
        out[pipeline] = len(rows)
    return out


# ============================================================================ verification
def _dense_job(job):
    d, chunk = job
    from sctc.dataset import dense_pairs
    from sctc.matching.matcher import compare
    out = []
    for left, right, genuine in dense_pairs(None)[chunk::8]:
        t0 = time.perf_counter()
        score = compare(load_template(d, left).without_envelope(), load_template(d, right).without_envelope()).score
        out.append((left, right, bool(genuine), float(score), time.perf_counter() - t0))
    return d, out


def stage_verification(pool):
    rows: dict = {}
    for d, part in pool.map(_dense_job, [(d, c) for d in DATABASES for c in range(8)]):
        rows.setdefault(d, []).extend(part)
    bozorth = {}
    for d in DATABASES:
        path = RESULTS / "baselines" / "bozorth3" / f"{d}.json"
        if not path.exists():
            raise RuntimeError(f"BOZORTH3 scores missing for {d}; run baselines/bozorth3.py first")
        bozorth[d] = read_json(path)["rows"]
    write_json(OUT / "verification.json", {"sctc": {d: sorted(v) for d, v in rows.items()}, "bozorth3": bozorth,
                                           "bozorth3_sha256": sha256_file(BOZORTH3)})
    return {"comparisons": sum(len(v) for v in rows.values())}


# ============================================================================ analysis
def _eer_difference(verification, databases, draws=2000):
    """Macro EER(SCTC) - EER(BOZORTH3) over ``databases``; fingers resampled within each database."""
    from sctc.metrics import fvc_eer
    rng = np.random.default_rng(SEED)
    data = []
    for d in databases:
        b3 = {(a, b): s for a, b, _, s in verification["bozorth3"][d]}
        rows = verification["sctc"][d]
        fingers = sorted({int(x.split("_")[0]) for a, b, *_ in rows for x in (a, b)})
        index = {f: n for n, f in enumerate(fingers)}
        g = [r for r in rows if r[2]]
        i = [r for r in rows if not r[2]]
        data.append({"gs": np.array([r[3] for r in g]), "gb": np.array([b3[(r[0], r[1])] for r in g]),
                     "is": np.array([r[3] for r in i]), "ib": np.array([b3[(r[0], r[1])] for r in i]),
                     "gf": np.array([index[int(r[0].split("_")[0])] for r in g]),
                     "if": np.array([[index[int(r[0].split("_")[0])], index[int(r[1].split("_")[0])]] for r in i]),
                     "n": len(fingers)})

    def macro(weights=None):
        diffs, sctc, b3 = [], [], []
        for k, x in enumerate(data):
            gw, iw = (None, None) if weights is None else weights[k]
            a = fvc_eer(x["gs"], x["is"], gw=gw, iw=iw)["eer"]
            b = fvc_eer(x["gb"], x["ib"], gw=gw, iw=iw)["eer"]
            diffs.append(a - b)
            sctc.append(a)
            b3.append(b)
        return float(np.mean(diffs)), float(np.mean(sctc)), float(np.mean(b3))

    point, eer_sctc, eer_b3 = macro()
    values = []
    for _ in range(draws):
        weights = []
        for x in data:
            counts = np.bincount(rng.integers(0, x["n"], x["n"]), minlength=x["n"]).astype(float)
            weights.append((counts[x["gf"]], counts[x["if"][:, 0]] * counts[x["if"][:, 1]]))
        if any(w[0].sum() == 0 or w[1].sum() == 0 for w in weights):
            continue
        values.append(macro(weights)[0])
    return {"difference": point, "low": float(np.quantile(values, 0.025)), "high": float(np.quantile(values, 0.975)),
            "macro_eer_sctc": eer_sctc, "macro_eer_bozorth3": eer_b3}


def _release_tests(rows):
    from sctc.metrics import exact_sign_test, paired_cluster_bootstrap_difference
    gen = sorted((r for r in rows if r["genuine"]), key=lambda r: (r["db"], r["triplet"], r["finger"], r["probe"]))
    cluster = np.array([f"{r['db']}|{r['finger']}" for r in gen])

    def vec(name):
        return np.array([r[name] for r in gen], float)

    def compare(a, b):
        d = paired_cluster_bootstrap_difference(vec(a), vec(b), cluster, seed=SEED)
        w, l = int(((vec(a) == 1) & (vec(b) == 0)).sum()), int(((vec(a) == 0) & (vec(b) == 1)).sum())
        return d | {"wins": w, "losses": l, "sign_test_p": exact_sign_test(w, l)}
    return gen, vec, compare


def stage_analyse(pool=None):
    from scipy.stats import beta
    from sctc.metrics import clopper_pearson, operating_points, fvc_eer
    primary = read_json(OUT / "protected_primary.json")
    rows, records = primary["rows"], primary["records"]
    verification = read_json(OUT / "verification.json")
    out = {"identity": runtime_identity(MINDTCT), "bozorth3_sha256": sha256_file(BOZORTH3),
           "admission": read_json(OUT / "admission.json")}

    def block(subset_rows, databases):
        gen, vec, compare = _release_tests(subset_rows)
        imp = [r for r in subset_rows if not r["genuine"] and r["reference"]]
        x = int(sum(r["SCTC"] for r in imp))
        upper = float(beta.ppf(0.95, x + 1, len(imp) - x)) if x < len(imp) else 1.0
        h1, h2 = compare("SCTC", "B2"), compare("SCTC", "B0")
        h4 = _eer_difference(verification, databases)
        schemes = SCHEMES["primary"]
        return {"genuine_attempts": len(gen), "impostor_attempts": len(imp),
                "release": {s: [int(vec(s).sum()), len(gen)] for s in schemes},
                "release_interval": {s: clopper_pearson(int(vec(s).sum()), len(gen)) for s in schemes},
                "release_gate_bypassed": {s: [int(sum(r[f"{s}_code_only"] for r in gen)), len(gen)] for s in schemes},
                "impostor_gate_on": {s: [int(sum(r[s] for r in imp)), len(imp)] for s in schemes},
                "impostor_gate_bypassed": {s: [int(sum(r[f"{s}_code_only"] for r in imp)), len(imp)]
                                           for s in schemes if s != "B0"},
                "H1": h1 | {"pass": bool(h1["difference"] >= MARGINS["H1"] and h1["low"] > 0)},
                "H2": h2 | {"pass": bool(h2["low"] > MARGINS["H2"])},
                "H3": {"impostor_releases": x, "attempts": len(imp), "upper_one_sided_95": upper,
                       "pass": bool(upper <= MARGINS["H3"])},
                "H4": h4 | {"pass": bool(h4["high"] <= MARGINS["H4"])},
                "ablations": {s: compare(s, "SCTC") for s in ("fixed48", "single_hard")} | {
                    "B1_vs_SCTC": compare("B1", "SCTC")}}

    fvc2004 = [d for d in DATABASES if edition_of(d) == PRIMARY_EDITION]
    out["primary_FVC2004"] = block([r for r in rows if r["db"] in fvc2004], fvc2004)
    out["all_databases"] = block(rows, DATABASES)
    out["per_edition"] = {e: block([r for r in rows if edition_of(r["db"]) == e],
                                   [d for d in DATABASES if edition_of(d) == e]) for e in EDITIONS}
    out["per_database"] = {}
    for d in DATABASES:
        sub = [r for r in rows if r["db"] == d]
        gen = [r for r in sub if r["genuine"]]
        vrows = verification["sctc"][d]
        g = [r[3] for r in vrows if r[2]]
        i = [r[3] for r in vrows if not r[2]]
        b3 = verification["bozorth3"][d]
        out["per_database"][d] = {
            "release": {s: [int(sum(r[s] for r in gen)), len(gen)] for s in SCHEMES["primary"]},
            "sctc_eer": fvc_eer(g, i)["eer"], "bozorth3_eer": fvc_eer([r[3] for r in b3 if r[2]],
                                                                      [r[3] for r in b3 if not r[2]])["eer"],
            "sctc_operating_points": operating_points(g, i)}
    # safety gates (all databases, all triplets)
    failures = sum(1 for r in records if r.get("failure"))
    lengths = {r["record_bytes"] for r in records if "record_bytes" in r}
    clean = all(r["header_fields"] == ["algorithm", "app_digest", "model_digest", "nonce", "revocation_nonce", "salt",
                                       "schema"] and not r["symbols_in_header"] for r in records if "record_bytes" in r)
    calibration = read_json(OUT / "calibration.json") if (OUT / "calibration.json").exists() else {}
    out["safety"] = {"S1": {"enrollment_failures": failures, "records": len(records),
                            "pass": failures <= 0.02 * len(records)},
                     "S2": {"record_lengths": sorted(lengths), "header_clean": clean,
                            "pass": len(lengths) == 1 and clean},
                     "S3": {"pass": bool(calibration.get("S3_test_database_excluded", False))}}
    # ablations of the descriptor and reference (triplet 123)
    base = {(r["db"], r["finger"], r["probe"]): r for r in rows if r["triplet"] == "123"}
    out["ablations_123"] = {}
    for pipeline in ("hard", "tracks"):
        alt = read_json(OUT / f"protected_{pipeline}.json")["rows"]
        merged = [dict(base[(r["db"], r["finger"], r["probe"])], ALT=r["SCTC"]) for r in alt]
        gen, vec, compare = _release_tests(merged)
        out["ablations_123"][pipeline] = compare("ALT", "SCTC")
    write_json(OUT / "summary.json", out)
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*.json"))
                if p.name != "MANIFEST.json"}
    write_json(OUT / "MANIFEST.json", manifest)
    return {k: out["primary_FVC2004"][k] for k in ("release", "H1", "H2", "H3", "H4")} | {"safety": out["safety"]}


STAGES = ("admit", "templates_hard", "references", "matches", "calibrate", "protected", "verification", "analyse")

if __name__ == "__main__":
    requested = list(STAGES) if sys.argv[1:] == ["all"] else sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        for stage in requested:
            t0 = time.perf_counter()
            value = globals()[f"stage_{stage}"](pool)
            if stage == "calibrate":
                write_json(OUT / "calibration.json", value)
            print(stage, f"{time.perf_counter() - t0:.0f}s", json.dumps(value, default=str)[:2000], flush=True)
