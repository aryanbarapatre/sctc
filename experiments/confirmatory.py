"""Confirmatory runner (PREREGISTRATION.md).

A *collection* is a set of images indexed by (subject, finger position, impression) with declared calibration and
test subjects, enrollment and probe impressions, and verification impressions.  Adapters:

  fvc-dry-run   FVC2000 Set B as calibration subjects, FVC2002 Set B as test subjects (design editions only; a
                rehearsal of the runner on development data, never a confirmatory result)
  casia         CASIA-FingerprintV5 (fails closed until its layout is fixed from the dataset's documentation)

Every intermediate result lives under results/confirmatory/<collection>-<manifest digest>/ so caches can never be
shared between collections or contents.  Pipelines:

  primary       RCH templates, union references         -> SCTC, B0, B1, B2, fixed48, single_hard
  hard          hard descriptor (s = 0), union references -> SCTC  (ablation)
  tracks        RCH templates, multi-observation tracks   -> SCTC  (ablation)

Usage: python experiments/confirmatory.py <collection> <stage> [...]
Stages: admit templates references attempts matches calibrate protected verification analyse all
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import hmac
import json
from pathlib import Path
import pickle
import sys
import time
from functools import lru_cache

import numpy as np

from common import (APP_ID, BOZORTH3, DATA_ROOT, MINDTCT, RESULTS, WORKERS, match_from_dict, match_to_dict,
                    read_json, record_material, template_from_bytes, template_to_bytes, write_json)
from sctc.identity import runtime_identity, sha256_file

PIPELINES = {"primary": ("rch", True), "hard": ("hard", True), "tracks": ("rch", False)}
SCHEMES_BY_PIPELINE = {"primary": ("SCTC", "B0", "B1", "B2", "fixed48", "single_hard"), "hard": ("SCTC",),
                       "tracks": ("SCTC",)}
IMPOSTOR_SUBJECTS = 10
VERIFICATION_IMPOSTORS = 30
DRAW_LABEL = b"sctc-confirmation-impostors-20261114"
BOOTSTRAP_SEED = 20261114
MARGINS = {"H1": 0.10, "H2": -0.10, "H3": 0.001, "H4": 0.01}


# ============================================================================ collections
@dataclass(frozen=True)
class Collection:
    name: str
    images: dict                  # (subject, position, impression) -> (path, dpi)
    calibration: tuple            # subjects
    test: tuple                   # subjects
    enroll: tuple                 # impressions
    probe: tuple
    verification: tuple           # impressions used for the verification protocol
    manifest_digest: str

    def positions(self, subject):
        return sorted({p for s, p, _ in self.images if s == subject})


def fvc_dry_run() -> Collection:
    from sctc.dataset import admit
    images, calibration, test = {}, [], []
    digests = []
    for edition, target in (("FVC2000", calibration), ("FVC2002", test)):
        for d in range(1, 5):
            dataset = admit(DATA_ROOT / edition.lower() / f"DB{d}_B", edition)
            digests.append(dataset.decoded_digest)
            for image in dataset.images:
                subject = f"{dataset.dataset_id}-{image.finger}"
                images[(subject, "0", image.impression)] = (str(image.path), dataset.dpi)
                if subject not in target:
                    target.append(subject)
    digest = hashlib.sha256("\n".join(digests).encode()).hexdigest()
    return Collection("fvc-dry-run", images, tuple(calibration), tuple(test), (1, 2, 3), (4, 5), (1, 2, 3, 4, 5),
                      digest)


def casia() -> Collection:
    raise NotImplementedError("CASIA-FingerprintV5 admission is not defined yet: its directory layout, image size and "
                              "resolution must first be copied from the dataset's documentation (PREREGISTRATION.md 3.1)")


COLLECTIONS = {"fvc-dry-run": fvc_dry_run, "casia": casia}


def folder(collection: Collection) -> Path:
    return RESULTS / "confirmatory" / f"{collection.name}-{collection.manifest_digest[:16]}"


_CURRENT = RESULTS / "confirmatory" / "_current"
_COLLECTION: dict = {}


def publish(collection: Collection) -> None:
    _CURRENT.mkdir(parents=True, exist_ok=True)
    (_CURRENT / f"{collection.name}.pkl").write_bytes(pickle.dumps(collection))


def get(name: str) -> Collection:
    """The admitted collection, loaded once per worker process."""
    if name not in _COLLECTION:
        _COLLECTION[name] = pickle.loads((_CURRENT / f"{name}.pkl").read_bytes())
    return _COLLECTION[name]


def _safe(key) -> str:
    return "__".join(str(x).replace("/", "_") for x in key)


# ============================================================================ templates
def _template_job(job):
    path, dpi, target, atom_radius = job
    target = Path(target)
    if target.exists():
        return
    from sctc.descriptor.template import extract
    template = extract(path, mindtct=str(MINDTCT), source_dpi=dpi, envelope=True, atom_radius=atom_radius)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(template_to_bytes(template))


def template_file(collection, variant, key) -> Path:
    return folder(collection) / "templates" / variant / f"{_safe(key)}.npz"


def load(collection, variant, key):
    return _load(collection.name, collection.manifest_digest, variant, key)


@lru_cache(maxsize=1500)
def _load(name, digest, variant, key):
    return template_from_bytes(template_file(get(name), variant, key).read_bytes())


def stage_templates(collection, pool):
    radius = {"rch": float(np.sqrt(10.0)), "hard": 0.0}
    jobs = [(path, dpi, str(template_file(collection, v, key)), radius[v])
            for v in ("rch", "hard") for key, (path, dpi) in sorted(collection.images.items())]
    list(pool.map(_template_job, jobs, chunksize=4))
    return {"templates": len(jobs)}


# ============================================================================ references
def records(collection):
    return [(s, p) for s in collection.calibration + collection.test for p in collection.positions(s)]


def _reference_job(job):
    name, pipeline, record = job
    collection = get(name)
    variant, singletons = PIPELINES[pipeline]
    from sctc.enrollment.union import EnrollmentError, build_union_reference
    try:
        templates = [load(collection, variant, (*record, i)) for i in collection.enroll]
        value = (build_union_reference(templates, singletons=singletons), None)
    except EnrollmentError as exc:
        value = (None, str(exc))
    path = folder(collection) / "references" / pipeline / f"{_safe(record)}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(value))
    return record, value[1]


def reference(collection, pipeline, record):
    return pickle.loads((folder(collection) / "references" / pipeline / f"{_safe(record)}.pkl").read_bytes())


def stage_references(collection, pool):
    out = {}
    for pipeline in PIPELINES:
        failures = dict(pool.map(_reference_job, [(collection.name, pipeline, r) for r in records(collection)]))
        out[pipeline] = {"records": len(failures), "failures": sum(1 for v in failures.values() if v)}
    return out


# ============================================================================ attempts (keyed draws)
def _draw(label: str, candidates):
    return sorted(candidates, key=lambda c: hmac.new(DRAW_LABEL, f"{label}|{c}".encode(), hashlib.sha256).digest())


def stage_attempts(collection, pool=None):
    genuine, impostor, secondary, calibration = [], [], [], []
    test = set(collection.test)
    for s, p in records(collection):
        own = [(s, p, i) for i in collection.probe]
        if s in test:
            genuine += [((s, p), probe) for probe in own]
            others = [o for o in collection.test if o != s and p in collection.positions(o)]
            for o in _draw(f"{s}|{p}", others)[:IMPOSTOR_SUBJECTS]:
                impostor += [((s, p), (o, p, i)) for i in collection.probe]
            for q in collection.positions(s):
                if q != p:
                    secondary += [((s, p), (s, q, i)) for i in collection.probe]
        else:
            calibration += [((s, p), probe) for probe in own]
    verification = []
    for s in collection.test:
        for p in collection.positions(s):
            v = collection.verification
            verification += [((s, p, v[a]), (s, p, v[b]), True) for a in range(len(v)) for b in range(a + 1, len(v))]
            others = [o for o in collection.test if o != s and p in collection.positions(o)]
            for o in _draw(f"verification|{s}|{p}", others)[:VERIFICATION_IMPOSTORS]:
                verification.append(((s, p, v[0]), (o, p, v[0]), False))
    out = {"genuine": genuine, "impostor": impostor, "secondary": secondary, "calibration": calibration,
           "verification": verification}
    path = folder(collection) / "attempts.pkl"
    path.write_bytes(pickle.dumps(out))
    return {k: len(v) for k, v in out.items()}


def attempts(collection):
    return pickle.loads((folder(collection) / "attempts.pkl").read_bytes())


# ============================================================================ matches
def _match_job(job):
    name, pipeline, record, probes = job
    collection = get(name)
    variant, _ = PIPELINES[pipeline]
    from sctc.matching.matcher import compare
    ref, _ = reference(collection, pipeline, record)
    value = None if ref is None else {probe: match_to_dict(compare(ref.template, load(collection, variant, probe)))
                                      for probe in probes}
    path = folder(collection) / "matches" / pipeline / f"{_safe(record)}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(value))
    return 0 if value is None else len(value)


def stage_matches(collection, pool):
    a = attempts(collection)
    by_record: dict = {}
    for kind in ("calibration", "genuine", "impostor", "secondary"):
        for record, probe in a[kind]:
            by_record.setdefault(record, []).append(probe)
    out = {}
    for pipeline in PIPELINES:
        out[pipeline] = sum(pool.map(_match_job, [(collection.name, pipeline, r, sorted(set(p)))
                                                  for r, p in by_record.items()]))
    return out


def matches_of(collection, pipeline, record):
    return pickle.loads((folder(collection) / "matches" / pipeline / f"{_safe(record)}.pkl").read_bytes())


# ============================================================================ calibration (calibration subjects only)
def _calibrate_job(job):
    name, pipeline = job
    collection = get(name)
    from sctc.calibration import TrainingRecord, fit_model
    variant, _ = PIPELINES[pipeline]
    cal = set(collection.calibration)
    descriptors = np.vstack([load(collection, variant, key).descriptor for key in sorted(collection.images)
                             if key[0] in cal and load(collection, variant, key).valid])
    training, used = [], set()
    for record in [r for r in records(collection) if r[0] in cal]:
        ref, _ = reference(collection, pipeline, record)
        found = matches_of(collection, pipeline, record)
        if ref is None or found is None:
            continue
        pairs = [(load(collection, variant, (*record, i)), match_from_dict(found[(*record, i)]))
                 for i in collection.probe]
        training.append(TrainingRecord(_safe(record), ref, pairs,
                                       record_material(collection.name, _safe(record), "calibration")))
        used.add(record[0])
    model = fit_model(f"{collection.name}-{pipeline}", tuple(sorted(cal)), descriptors, training)
    return pipeline, model.to_dict(), sorted(used)


def stage_calibrate(collection, pool):
    out = {}
    for pipeline, model, used in pool.map(_calibrate_job, [(collection.name, p) for p in PIPELINES]):
        write_json(folder(collection) / "models" / f"{pipeline}.json", model)
        out[pipeline] = {"calibration_subjects_used": len(used),
                         "S3_no_test_subject": not (set(used) & set(collection.test))
                         and set(model["training_datasets"]) <= set(collection.calibration)}
    return out


# ============================================================================ protected outcomes
def _protected_job(job):
    name, pipeline, record, probes = job
    collection = get(name)
    from baselines.coded import SCHEMES, enroll_scheme, recover_scheme
    from sctc.enrollment.union import EnrollmentError
    from sctc.model import Model
    from sctc.protect import enroll_reference, gate_passed, open_record, recover_with_match
    from sctc.record import Header
    variant, _ = PIPELINES[pipeline]
    model = Model.from_dict(read_json(folder(collection) / "models" / f"{pipeline}.json"))
    reference, failure = globals()["reference"](collection, pipeline, record)
    material = record_material(collection.name, _safe(record), "evaluation")
    states, record_info = {}, {"failure": failure}
    if reference is not None:
        try:
            t0 = time.perf_counter()
            enrollment = enroll_reference(reference, material["app_key"], APP_ID, model, salt=material["salt"],
                                          nonce=material["nonce"], revocation_nonce=material["revocation_nonce"],
                                          secret=material["secret"])
            header, size = Header.decode(enrollment.record)
            record_info.update({"seconds_coding": time.perf_counter() - t0, "record_bytes": len(enrollment.record),
                                "n": enrollment.diagnostics["n"],
                                "header_fields": sorted(vars(header)), "header_bytes": size,
                                "symbols_outside_ciphertext": enrollment.diagnostics["enrolled_symbols"]
                                in enrollment.record[:size]})
            states["SCTC"] = (enrollment, open_record(enrollment.record, material["app_key"], APP_ID, model))
        except EnrollmentError as exc:
            record_info["failure"] = str(exc)
        for scheme in SCHEMES_BY_PIPELINE[pipeline]:
            if scheme in SCHEMES:
                states[scheme] = enroll_scheme(SCHEMES[scheme], reference, material, APP_ID, model)
                record_info[f"{scheme}_enrolled"] = states[scheme] is not None
    found = matches_of(collection, pipeline, record) or {}
    rows = []
    for kind, probe in probes:
        row = {"record": record, "probe": probe, "kind": kind}
        if reference is None or probe not in found:
            row.update({"gate": False, **{f"{n}": False for n in SCHEMES_BY_PIPELINE[pipeline]},
                        **{f"{n}_code_only": False for n in SCHEMES_BY_PIPELINE[pipeline]}})
            rows.append(row)
            continue
        match = match_from_dict(found[probe])
        probe_template = load(collection, variant, probe)
        gate = gate_passed(match)
        row["gate"], row["score"] = bool(gate), float(match.score)
        for scheme in SCHEMES_BY_PIPELINE[pipeline]:
            name = scheme
            if name == "B0":
                ok = True
            elif name == "SCTC":
                if "SCTC" not in states:
                    row["SCTC"] = row["SCTC_code_only"] = False
                    continue
                enrollment, parts = states["SCTC"]
                t0 = time.perf_counter()
                result = recover_with_match(parts, probe_template, match, APP_ID, model, enforce_gate=False)
                row["seconds_decoding"] = time.perf_counter() - t0
                if result.accepted and result.final_key != enrollment.final_key:
                    raise RuntimeError("verified secret produced a different released key")
                ok = result.accepted
            else:
                state = states.get(name)
                ok = state is not None and recover_scheme(SCHEMES[name], state, reference, probe_template, match, model)
            row[name] = bool(gate and ok)
            row[f"{name}_code_only"] = bool(ok)
        rows.append(row)
    return record, record_info, rows


def stage_protected(collection, pool):
    a = attempts(collection)
    by_record: dict = {}
    for kind in ("genuine", "impostor", "secondary"):
        for record, probe in a[kind]:
            by_record.setdefault(record, []).append((kind, probe))
    out = {}
    for pipeline in PIPELINES:
        result = list(pool.map(_protected_job, [(collection.name, pipeline, r, p) for r, p in by_record.items()]))
        payload = {"records": {r: info for r, info, _ in result}, "rows": [row for _, _, rows in result
                                                                           for row in rows]}
        path = folder(collection) / "outcomes" / f"{pipeline}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(payload))
        out[pipeline] = len(payload["rows"])
    return out


# ============================================================================ verification (H4)
def _sctc_verification_job(job):
    name, pairs = job
    collection = get(name)
    from sctc.matching.matcher import compare
    return [(left, right, genuine, compare(load(collection, "rch", left).without_envelope(),
                                           load(collection, "rch", right).without_envelope()).score)
            for left, right, genuine in pairs]


def _xyt_job(job):
    import subprocess
    import tempfile
    path, target = job
    target = Path(target)
    if target.exists():
        return
    with tempfile.TemporaryDirectory(prefix="sctc_conf_xyt_") as tmp:
        base = Path(tmp) / "out"
        proc = subprocess.run([str(MINDTCT), path, str(base)], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            from PIL import Image
            jpeg = Path(tmp) / "converted.jpg"
            with Image.open(path) as handle:
                handle.convert("L").save(jpeg, format="JPEG", quality=100, subsampling=0)
            subprocess.run([str(MINDTCT), str(jpeg), str(base)], capture_output=True, text=True, check=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base.with_suffix(".xyt").read_bytes())


def _bozorth_job(job):
    import subprocess
    import tempfile
    name, pairs = job
    collection = get(name)
    xyt = folder(collection) / "xyt"
    with tempfile.TemporaryDirectory(prefix="sctc_conf_b3_") as tmp:
        mates = Path(tmp) / "mates.lis"
        mates.write_text("".join(f"{xyt / (_safe(a) + '.xyt')}\n{xyt / (_safe(b) + '.xyt')}\n" for a, b, _ in pairs))
        proc = subprocess.run([str(BOZORTH3), "-A", "outfmt=s", "-M", str(mates)], capture_output=True, text=True,
                              check=True)
    scores = [float(x) for x in proc.stdout.split()]
    if len(scores) != len(pairs):
        raise RuntimeError("BOZORTH3 returned an unexpected number of scores")
    return [(a, b, g, s) for (a, b, g), s in zip(pairs, scores)]


def stage_verification(collection, pool):
    pairs = attempts(collection)["verification"]
    chunks = [pairs[i::4 * WORKERS] for i in range(4 * WORKERS)]
    sctc_scores = [r for part in pool.map(_sctc_verification_job, [(collection.name, c) for c in chunks]) for r in part]
    needed = sorted({k for a, b, _ in pairs for k in (a, b)})
    list(pool.map(_xyt_job, [(collection.images[k][0], str(folder(collection) / "xyt" / f"{_safe(k)}.xyt"))
                             for k in needed], chunksize=4))
    b3 = [r for part in pool.map(_bozorth_job, [(collection.name, c) for c in chunks]) for r in part]
    path = folder(collection) / "verification.pkl"
    path.write_bytes(pickle.dumps({"sctc": sctc_scores, "bozorth3": b3}))
    return {"comparisons": len(pairs)}


# ============================================================================ analysis
def _paired_eer_difference(sctc, b3, *, draws=2000):
    """EER(SCTC) - EER(BOZORTH3) and its subject-cluster bootstrap 95% interval (pairs weighted by subject draws)."""
    from sctc.metrics import fvc_eer
    key = {(a, b): s for a, b, _, s in b3}
    g = [(a[0], b[0], s, key[(a, b)]) for a, b, gen, s in sctc if gen]
    i = [(a[0], b[0], s, key[(a, b)]) for a, b, gen, s in sctc if not gen]
    subjects = sorted({x for row in g + i for x in row[:2]})
    index = {s: n for n, s in enumerate(subjects)}
    gs, gb = np.array([r[2] for r in g]), np.array([r[3] for r in g])
    im_s, im_b = np.array([r[2] for r in i]), np.array([r[3] for r in i])
    g_idx = np.array([index[r[0]] for r in g])
    i_idx = np.array([[index[r[0]], index[r[1]]] for r in i])
    point = fvc_eer(gs, im_s)["eer"] - fvc_eer(gb, im_b)["eer"]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = []
    for _ in range(draws):
        counts = np.bincount(rng.integers(0, len(subjects), len(subjects)), minlength=len(subjects)).astype(float)
        gw, iw = counts[g_idx], counts[i_idx[:, 0]] * counts[i_idx[:, 1]]
        if gw.sum() == 0 or iw.sum() == 0:
            continue
        values.append(fvc_eer(gs, im_s, gw=gw, iw=iw)["eer"] - fvc_eer(gb, im_b, gw=gw, iw=iw)["eer"])
    return {"difference": float(point), "low": float(np.quantile(values, 0.025)),
            "high": float(np.quantile(values, 0.975)), "eer_sctc": fvc_eer(gs, im_s)["eer"],
            "eer_bozorth3": fvc_eer(gb, im_b)["eer"]}


def stage_analyse(collection, pool=None):
    from scipy.stats import beta
    from sctc.metrics import clopper_pearson, exact_sign_test, paired_cluster_bootstrap_difference
    primary = pickle.loads((folder(collection) / "outcomes" / "primary.pkl").read_bytes())
    rows = primary["rows"]
    gen = sorted((r for r in rows if r["kind"] == "genuine"), key=lambda r: (r["record"], r["probe"]))
    imp = [r for r in rows if r["kind"] == "impostor"]
    sec = [r for r in rows if r["kind"] == "secondary"]
    cluster = np.array([r["record"][0] for r in gen])

    def vec(name):
        return np.array([r[name] for r in gen], float)

    def compare(a, b):
        d = paired_cluster_bootstrap_difference(vec(a), vec(b), cluster, seed=BOOTSTRAP_SEED)
        w, l = int(((vec(a) == 1) & (vec(b) == 0)).sum()), int(((vec(a) == 0) & (vec(b) == 1)).sum())
        return d | {"wins": w, "losses": l, "sign_test_p": exact_sign_test(w, l)}

    out = {"collection": collection.name, "manifest_digest": collection.manifest_digest,
           "identity": runtime_identity(MINDTCT), "bozorth3_sha256": sha256_file(BOZORTH3),
           "genuine_attempts": len(gen), "impostor_attempts": len(imp), "secondary_impostor_attempts": len(sec)}
    out["release"] = {name: [int(vec(name).sum()), len(gen)] for name in SCHEMES_BY_PIPELINE["primary"]}
    out["release_gate_bypassed"] = {name: [int(sum(r[f"{name}_code_only"] for r in gen)), len(gen)]
                                    for name in SCHEMES_BY_PIPELINE["primary"]}
    h1, h2 = compare("SCTC", "B2"), compare("SCTC", "B0")
    x = int(sum(r["SCTC"] for r in imp))
    upper = float(beta.ppf(0.95, x + 1, len(imp) - x)) if x < len(imp) else 1.0
    verification = pickle.loads((folder(collection) / "verification.pkl").read_bytes())
    h4 = _paired_eer_difference(verification["sctc"], verification["bozorth3"])
    out["hypotheses"] = {
        "H1": h1 | {"pass": bool(h1["difference"] >= MARGINS["H1"] and h1["low"] > 0)},
        "H2": h2 | {"pass": bool(h2["low"] > MARGINS["H2"])},
        "H3": {"impostor_releases": x, "attempts": len(imp), "upper_one_sided_95": upper,
               "pass": bool(upper <= MARGINS["H3"])},
        "H4": h4 | {"pass": bool(h4["high"] <= MARGINS["H4"])}}
    infos = [info for r, info in primary["records"].items() if r[0] in set(collection.test)]
    failures = sum(1 for info in infos if info.get("failure"))
    lengths = {info["record_bytes"] for info in infos if "record_bytes" in info}
    header_ok = all(info["header_fields"] == ["algorithm", "app_digest", "model_digest", "nonce", "revocation_nonce",
                                              "salt", "schema"] and not info["symbols_outside_ciphertext"]
                    for info in infos if "record_bytes" in info)
    calibration = read_json(folder(collection) / "calibration.json") if (folder(collection) /
                                                                          "calibration.json").exists() else {}
    scheme_failures = {s: sum(1 for info in infos if info.get(f"{s}_enrolled") is False)
                       for s in ("B1", "B2", "fixed48", "single_hard")}
    out["safety"] = {"S1": {"enrollment_failures": failures, "records": len(infos),
                            "pass": failures <= 0.02 * len(infos), "baseline_enrollment_failures": scheme_failures},
                     "S2": {"constant_length": len(lengths) == 1, "record_lengths": sorted(lengths),
                            "header_clean": header_ok, "pass": len(lengths) == 1 and header_ok},
                     "S3": {"pass": all(v.get("S3_no_test_subject", False) for v in calibration.values())
                            if calibration else None}}
    out["descriptive"] = {
        "impostor_gate_bypassed": {n: [int(sum(r[f"{n}_code_only"] for r in imp)), len(imp)]
                                   for n in SCHEMES_BY_PIPELINE["primary"] if n != "B0"},
        "impostor_gate_on": {n: [int(sum(r[n] for r in imp)), len(imp)] for n in SCHEMES_BY_PIPELINE["primary"]},
        "secondary_impostor_gate_on": {n: [int(sum(r[n] for r in sec)), len(sec)]
                                       for n in SCHEMES_BY_PIPELINE["primary"]},
        "sctc_release_interval": clopper_pearson(int(vec("SCTC").sum()), len(gen)),
        "median_decoding_seconds": float(np.median([r["seconds_decoding"] for r in gen if "seconds_decoding" in r]))
        if gen else None}
    for pipeline in ("hard", "tracks"):
        path = folder(collection) / "outcomes" / f"{pipeline}.pkl"
        if path.exists():
            other = {(r["record"], r["probe"]): r for r in pickle.loads(path.read_bytes())["rows"]}
            alt = np.array([other[(r["record"], r["probe"])]["SCTC"] for r in gen], float)
            d = paired_cluster_bootstrap_difference(alt, vec("SCTC"), cluster, seed=BOOTSTRAP_SEED)
            out["descriptive"][f"ablation_{pipeline}_minus_SCTC"] = d | {"release": [int(alt.sum()), len(gen)]}
    for name in ("fixed48", "single_hard"):
        out["descriptive"][f"ablation_{name}_minus_SCTC"] = compare(name, "SCTC")
    write_json(folder(collection) / "summary.json", out)
    return {k: out[k] for k in ("release", "hypotheses", "safety")}


STAGES = ["templates", "references", "attempts", "matches", "calibrate", "protected", "verification", "analyse"]

if __name__ == "__main__":
    name, requested = sys.argv[1], sys.argv[2:]
    collection = COLLECTIONS[name]()
    folder(collection).mkdir(parents=True, exist_ok=True)
    publish(collection)
    write_json(folder(collection) / "manifest.json",
               {"collection": collection.name, "manifest_digest": collection.manifest_digest,
                "images": len(collection.images), "calibration_subjects": list(collection.calibration),
                "test_subjects": list(collection.test), "enroll": list(collection.enroll),
                "probe": list(collection.probe), "verification": list(collection.verification)})
    if requested == ["all"]:
        requested = STAGES
    with ProcessPoolExecutor(WORKERS) as pool:
        for stage in requested:
            t0 = time.perf_counter()
            value = globals()[f"stage_{stage}"](collection, pool)
            if stage == "calibrate":
                write_json(folder(collection) / "calibration.json", value)
            print(stage, f"{time.perf_counter() - t0:.0f}s", json.dumps(value, default=str)[:1500], flush=True)
