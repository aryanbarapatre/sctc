"""Design-edition diagnostics (internal/DESIGN_PROTOCOL.md).  FVC2000 and FVC2002 only.

Usage: python experiments/design_diagnostics.py <stage> [...]
Stages: d0 d9 d10 d1 d2 d3 d4 d5 d6 d11 d7
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import sys
import time

import numpy as np
from scipy.stats import spearmanr

from common import RESULTS, SCTC_ROOT, WORKERS, read_json, write_json
from engine import FINGERS, PROBES, Reading, Variant, build_caches, _population_job
from evaluate import DESIGN_DATABASES, evaluate, fit_fold, theta_for, training_databases
from sctc.identity import runtime_identity

OUT = RESULTS / "design"
PROTOCOL = SCTC_ROOT / "internal" / "DESIGN_PROTOCOL.md"
R0 = Variant("R0", Reading("matched"), "envelope", False, "affinity")


def protocol_digest() -> str:
    frozen = (SCTC_ROOT / "internal" / "DESIGN_PROTOCOL.sha256").read_text().strip()
    actual = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    if frozen != actual:
        raise RuntimeError("DESIGN_PROTOCOL.md differs from its frozen digest; refusing to run")
    return actual


def bundle(name: str, value: dict) -> str:
    value = dict(value, protocol_sha256=protocol_digest(), identity=runtime_identity(check_pins=True))
    return write_json(OUT / f"{name}.json", value)


def _evaluate_job(job):
    variant, test, collect = job
    result = evaluate(variant, test, collect_bits=collect)
    fold = result.pop("fold")
    result["fold"] = {"tau_digest": hashlib.sha256(fold.tau.tobytes()).hexdigest(), "sigma0": fold.sigma0.tolist(),
                      "law": list(fold.law), "theta": fold.theta,
                      "byte_model": fold.byte_model.to_dict() if fold.byte_model else None}
    if collect:
        from evaluate import theta_for as _theta
        population, theta = _theta(training_databases(test), variant)
        result["theta"] = theta
        result["population"] = population
    return test, result


def run_variant(variant: Variant, pool, *, collect=False, databases=DESIGN_DATABASES) -> dict:
    build_caches(databases if variant.reading.mode in ("matched", "blind_pairs") else databases, variant.reading, pool)
    list(pool.map(_population_job, [(d, variant.reading) for d in databases]))
    return dict(pool.map(_evaluate_job, [(variant, d, collect) for d in databases]))


def summarise(results: dict) -> dict:
    rows = [r for d in results.values() for r in d["rows"]]
    gen = [r for r in rows if r["genuine"]]
    imp = [r for r in rows if not r["genuine"] and r["enrolled"]]
    read = sum(r["read"] for r in imp)
    retained = sum(r["retained"] for r in imp)
    out = {"genuine_release": [sum(r["released"] for r in gen), len(gen)],
           "gate_passing_genuine_release": [sum(r["released"] for r in gen if r["gate"]),
                                            sum(1 for r in gen if r["gate"])],
           "code_only_impostor": [sum(r["code_only"] for r in imp), len(imp)],
           "gate_on_impostor": [sum(r["released"] for r in rows if not r["genuine"]),
                                sum(1 for r in rows if not r["genuine"])],
           "impostor_read_agreement": sum(r["read_correct"] for r in imp) / max(read, 1),
           "impostor_retained_agreement": sum(r["retained_correct"] for r in imp) / max(retained, 1),
           "genuine_read_agreement": sum(r["read_correct"] for r in gen if r["enrolled"])
           / max(sum(r["read"] for r in gen if r["enrolled"]), 1),
           "impostor_S_p999": float(np.quantile([r["S"] for r in imp], 0.999)) if imp else None,
           "impostor_S_max": int(max(r["S"] for r in imp)) if imp else None,
           "mean_n": float(np.mean([x["n"] for d in results.values() for x in d["records"] if x["enrolled"]])),
           "enrollment_failures": sum(not x["enrolled"] for d in results.values() for x in d["records"])}
    for name, subset in (("genuine", [r for r in gen if r["enrolled"]]), ("impostor", imp)):
        cls = np.array([r["by_class"] for r in subset]).sum(axis=0)
        out[f"{name}_agreement_by_class"] = {c: [int(cls[i][0]), int(cls[i][1]),
                                                 float(cls[i][1] / cls[i][0]) if cls[i][0] else None]
                                             for i, c in enumerate(("matched", "covered_unmatched", "uncovered"))}
    return out


def released_vector(results: dict):
    rows = sorted((r for d in results.values() for r in d["rows"] if r["genuine"]),
                  key=lambda r: (r["db"], r["finger"], r["probe"]))
    return np.array([r["released"] for r in rows], float), np.array([f"{r['db']}|{r['finger']}" for r in rows])


def compare_release(a: dict, b: dict) -> dict:
    from sctc.metrics import paired_cluster_bootstrap_difference
    va, cluster = released_vector(a)
    vb, _ = released_vector(b)
    return paired_cluster_bootstrap_difference(va, vb, cluster, seed=20261113)


def _save_variant(variant: Variant, results: dict) -> None:
    write_json(OUT / "variants" / f"{variant.name}.json",
               {"variant": repr(variant), "summary": summarise(results),
                "rows": [r for d in results.values() for r in d["rows"]],
                "records": {d: v["records"] for d, v in results.items()},
                "folds": {d: v["fold"] for d, v in results.items()}})


# ============================================================================ D0
def stage_d0(pool):
    results = run_variant(R0, pool)
    _save_variant(R0, results)
    phase1 = {}
    for d in DESIGN_DATABASES:
        for r in read_json(RESULTS / "phase1" / "arms_new" / f"{d}.json")["rows"]:
            phase1[(d, r["finger"], r["probe"])] = r
    mismatch = []
    for d, res in results.items():
        for r in res["rows"]:
            p = phase1[(d, r["finger"], r["probe"])]
            if (r["released"], r["code_only"]) != (p["success"], p["code_only_success"]):
                mismatch.append([d, r["finger"], r["probe"], r["released"], r["code_only"], p["success"],
                                 p["code_only_success"]])
    value = {"attempts": sum(len(v["rows"]) for v in results.values()), "mismatches": mismatch,
             "pass": not mismatch, "summary": summarise(results)}
    bundle("D0", value)
    return {k: v for k, v in value.items() if k != "summary"} | {"summary": value["summary"]}


# ============================================================================ D9
def stage_d9(pool):
    from sctc.coding.selection import predicted_agreement
    results = run_variant(R0, pool, collect=True)
    pred, measured, reads, signatures = [], [], [], {"geometry": [0, 0], "topology": [0, 0], "cross": [0, 0]}
    per_db = {}
    for d, res in results.items():
        population, theta = res["population"], res["theta"]
        from engine import references
        refs = references(d)
        counts = {}
        for f, p, genuine, agree in res["bits"]:
            if genuine:
                continue
            key = (f, p)
            acc = counts.setdefault(key, np.zeros((8, 2)))
            acc[:, 0] += agree
            acc[:, 1] += 1
        db_pred, db_meas, db_reads = [], [], []
        for record in res["records"]:
            if "selection" not in record:
                continue
            f = record["finger"]
            reference = refs[f][0]
            fdesc = reference.template.descriptor
            from evaluate import fit_fold
            for p, s in enumerate(record["selection"]):
                acc = counts.get((f, p))
                if acc is None:
                    continue
                pairs = [(a, b) for a, b, _ in s["pairs"]]
                tau = res_tau(res, d)[[c for _, _, c in s["pairs"]]]
                signs = 2 * np.asarray(s["bits"]) - 1
                prediction = predicted_agreement(population, theta, fdesc[s["entry"]], pairs, tau, signs)
                for k in range(8):
                    db_pred.append(prediction[k])
                    db_meas.append(acc[k, 0] / acc[k, 1])
                    db_reads.append(acc[k, 1])
                    a, b = pairs[k]
                    fam = "geometry" if b < 48 else ("topology" if a >= 48 else "cross")
                    signatures[fam][0] += acc[k, 0]
                    signatures[fam][1] += acc[k, 1]
        per_db[d] = {"theta": theta, "bits": len(db_pred)}
        pred += db_pred
        measured += db_meas
        reads += db_reads
    pred, measured, reads = np.array(pred), np.array(measured), np.array(reads)
    order = np.argsort(pred, kind="mergesort")
    bins = np.array_split(order, 20)
    bp = np.array([np.average(pred[b], weights=reads[b]) for b in bins])
    bm = np.array([np.average(measured[b], weights=reads[b]) for b in bins])
    bw = np.array([reads[b].sum() for b in bins])
    slope, intercept = np.polyfit(bp, bm, 1, w=np.sqrt(bw))
    rho_bins = float(spearmanr(bp, bm).statistic)
    rho_bits = float(spearmanr(pred, measured).statistic)
    value = {"slope": float(slope), "intercept": float(intercept), "spearman_bins": rho_bins,
             "spearman_bits": rho_bits, "pass": bool(0.7 <= slope <= 1.3 and rho_bins >= 0.5),
             "bins": [{"predicted": float(x), "measured": float(y), "reads": int(w)} for x, y, w in zip(bp, bm, bw)],
             "mean_predicted": float(np.average(pred, weights=reads)),
             "mean_measured": float(np.average(measured, weights=reads)), "bits": int(len(pred)),
             "per_database": per_db,
             "agreement_by_family": {k: v[0] / max(v[1], 1) for k, v in signatures.items()}}
    bundle("D9", value)
    return value


_TAU = {}


def res_tau(res, d):
    if d not in _TAU:
        from evaluate import DESIGN_DATABASES as _  # noqa: F401
        from engine import population_descriptors
        from sctc.coding.bits import population_median_table
        _TAU[d] = population_median_table(np.vstack([population_descriptors(t, R0.reading)
                                                     for t in training_databases(d)]))
    return _TAU[d]


# ============================================================================ D10
def stage_d10(pool):
    base = read_json(OUT / "variants" / "R0.json")
    r0 = {d: {"rows": [r for r in base["rows"] if r["db"] == d],
              "records": base["records"][d]} for d in DESIGN_DATABASES}
    s0 = summarise(r0)
    out = {"R0": s0}
    blind = Variant("D10a_blind_pairs", Reading("blind_pairs"), "envelope", False, "affinity")
    transfer = Variant("D10b_transfer", Reading("matched"), "envelope", True, "affinity")
    for variant in (blind, transfer):
        results = run_variant(variant, pool)
        _save_variant(variant, results)
        s = summarise(results)
        diff = compare_release(results, r0)
        out[variant.name] = {"summary": s, "release_difference": diff,
                             "pass": bool(s["impostor_read_agreement"] <= 0.5 * s0["impostor_read_agreement"]
                                          and diff["difference"] >= -0.02)}
    bundle("D10", out)
    return out


# ============================================================================ D1
def atom_radius_for(train, matcher: str = "full") -> tuple[float, float]:
    """s = sqrt(5 v / 4), v the mean per-axis variance of genuine correspondence residuals (training fold)."""
    from common import load_template, match_from_dict
    from engine import matches, references
    squares = []
    for d in train:
        refs, ms = references(d, matcher), matches(d, matcher)
        for f in FINGERS:
            reference, _ = refs[f]
            if reference is None:
                continue
            for imp in PROBES:
                m = match_from_dict(ms[str(f)][f"{f}_{imp}"])
                if not m.matched_count:
                    continue
                probe = load_template(d, f"{f}_{imp}")
                residual = reference.template.points[m.correspondences[:, 0]] \
                    - m.transform.apply_points(probe.points[m.correspondences[:, 1]])
                squares.append(residual ** 2)
    v = float(np.mean(np.vstack(squares)))
    return float(np.sqrt(5.0 * v / 4.0)), v


def anchor_variant(name, r0, s, *, mode="anchor", bits="pflip", retention="blind", poses=1, topology=True):
    return Variant(name, Reading(mode, r0, round(s, 3), topology, poses), bits, False, retention)


def run_fold_variants(make_variant, pool, databases=DESIGN_DATABASES):
    """Per test database, a variant whose reading depends on the fold; caches built for the whole edition."""
    variants = {d: make_variant(d) for d in databases}
    needed = {}
    for d, v in variants.items():
        for t in (d,) + training_databases(d):
            needed.setdefault(v.reading, set()).add(t)
    for reading, dbs in needed.items():
        build_caches(sorted(dbs), reading, pool)
        list(pool.map(_population_job, [(t, reading) for t in sorted(dbs)]))
    return dict(pool.map(_evaluate_job, [(variants[d], d, False) for d in databases])), variants


def _d1_rules(s, s0):
    security = s["code_only_impostor"][0] == 0 and s["impostor_S_p999"] <= 0
    rate = s["gate_passing_genuine_release"][0] / s["gate_passing_genuine_release"][1]
    base = s0["gate_passing_genuine_release"][0] / s0["gate_passing_genuine_release"][1]
    return bool(security), bool(rate >= base)


def stage_d1(pool):
    base = read_json(OUT / "variants" / "R0.json")
    r0_results = {d: {"rows": [r for r in base["rows"] if r["db"] == d], "records": base["records"][d]}
                  for d in DESIGN_DATABASES}
    s0 = summarise(r0_results)
    radii = {d: atom_radius_for(training_databases(d)) for d in DESIGN_DATABASES}
    out = {"atom_radius": {d: {"s": s, "v": v} for d, (s, v) in radii.items()}, "grid": {}}
    for inner in (8.0, 12.0, 16.0):
        results, variants = run_fold_variants(lambda d: anchor_variant(f"D1_anchor_r{inner:g}", inner, radii[d][0]),
                                              pool)
        variant = next(iter(variants.values()))
        _save_variant(replace_name(variant, f"D1_anchor_r{inner:g}"), results)
        s = summarise(results)
        security, utility = _d1_rules(s, s0)
        out["grid"][f"{inner:g}"] = {"summary": s, "security": security, "utility": utility,
                                     "release_difference": compare_release(results, r0_results)}
    best = max(out["grid"], key=lambda r: (out["grid"][r]["summary"]["gate_passing_genuine_release"][0]
                                           / out["grid"][r]["summary"]["gate_passing_genuine_release"][1],
                                           -out["grid"][r]["summary"]["impostor_S_p999"]))
    out["chosen_r0"] = float(best)
    out["security"], out["utility"] = out["grid"][best]["security"], out["grid"][best]["utility"]
    if out["security"] and not out["utility"]:
        results, _ = run_fold_variants(lambda d: anchor_variant("D1_hybrid", float(best), radii[d][0], mode="hybrid"),
                                       pool)
        s = summarise(results)
        security, utility = _d1_rules(s, s0)
        out["hybrid"] = {"summary": s, "security": security, "utility": utility,
                         "release_difference": compare_release(results, r0_results)}
    bundle("D1", out)
    return out


def replace_name(variant, name):
    from dataclasses import replace
    return replace(variant, name=name)


# ============================================================================ D2
def _r0_results():
    base = read_json(OUT / "variants" / "R0.json")
    return {d: {"rows": [r for r in base["rows"] if r["db"] == d], "records": base["records"][d]}
            for d in DESIGN_DATABASES}


def stage_d2(pool):
    r0 = _r0_results()
    s0 = summarise(r0)
    variant = Variant("D2_blind_retention", Reading("matched"), "envelope", False, "blind")
    results = run_variant(variant, pool)
    _save_variant(variant, results)
    s = summarise(results)
    diff = compare_release(results, r0)
    out = {"R0": {k: s0[k] for k in ("genuine_release", "impostor_read_agreement", "impostor_retained_agreement")},
           "blind": s, "release_difference": diff,
           "retention_gap": s["impostor_retained_agreement"] - s["impostor_read_agreement"],
           "pass": bool(diff["difference"] >= -0.01
                        and abs(s["impostor_retained_agreement"] - s["impostor_read_agreement"]) <= 0.02)}
    bundle("D2", out)
    return out


# ============================================================================ adopted configuration so far
def adopted(poses: int = 1, **overrides):
    """make_variant(d) for the reading adopted after D1 (anchor, hybrid, or the R0 reading)."""
    d1 = read_json(OUT / "D1.json")
    radii = {d: v["s"] for d, v in d1["atom_radius"].items()}
    r0 = d1["chosen_r0"]
    if d1["security"] and d1["utility"]:
        mode = "anchor"
    elif d1.get("hybrid", {}).get("security") and d1.get("hybrid", {}).get("utility"):
        mode = "hybrid"
    else:
        mode = None
    bits = overrides.pop("bits", "pflip")
    topology = overrides.pop("topology", True)
    if mode is None:
        return lambda d: Variant("adopted_R0", Reading("matched", poses=poses), "envelope", False, "affinity"), None
    return (lambda d: anchor_variant(f"adopted_{mode}", r0, radii[d], mode=mode, bits=bits, poses=poses,
                                     topology=topology)), mode


# ============================================================================ D3
def stage_d3(pool):
    make, mode = adopted(poses=4)
    results, _ = run_fold_variants(make, pool)
    rows = [r for d in results.values() for r in d["rows"]]
    gen_fail = [r for r in rows if r["genuine"] and r["enrolled"] and not r["gate"]]
    gen_fail_all = [r for r in rows if r["genuine"] and not r["gate"]]
    imp = [r for r in rows if not r["genuine"] and r["enrolled"]]
    out = {"mode": mode, "gate_failing_genuine": len(gen_fail_all), "per_H": {}}
    for h, index in ((1, 0), (2, 1), (4, 3)):
        recovered = sum(r["any_pose"][min(index, len(r["any_pose"]) - 1)] for r in gen_fail)
        impostor = sum(r["any_pose"][min(index, len(r["any_pose"]) - 1)] for r in imp)
        genuine_all = sum(r["any_pose"][min(index, len(r["any_pose"]) - 1)] for r in rows
                          if r["genuine"] and r["enrolled"])
        out["per_H"][h] = {"recovered_gate_failing": recovered, "share": recovered / max(len(gen_fail_all), 1),
                           "impostor_releases": impostor, "impostor_attempts": len(imp),
                           "genuine_release_no_gate": [genuine_all, sum(1 for r in rows if r["genuine"])],
                           "pass": bool(recovered >= 0.25 * len(gen_fail_all) and impostor == 0)}
    passing = [h for h, v in out["per_H"].items() if v["pass"]]
    out["chosen_H"] = max(passing) if passing else None
    bundle("D3", out)
    return out


# ============================================================================ D5
def stage_d5(pool):
    """Calibration of predicted release: independent homogeneous law vs overlap mixture with per-symbol laws."""
    from sctc.coding.release import (fit_mixture_weights, half_plane_masks, mixture_coverage,
                                     mixture_release_probability, release_probability)
    from engine import load_cache, references
    from evaluate import enroll, fit_fold, symbol_reads
    from common import record_material, APP_ID
    from sctc.keys import DOMAINS
    make, mode = adopted()
    out = {"mode": mode, "per_database": {}}
    predictions = {"independent": [], "mixture": []}
    observed = []
    for test in DESIGN_DATABASES:
        variant = make(test)
        fold = fit_fold(variant, test)
        train = training_databases(test)
        # per-symbol law by enrolled symbol error bin, and scenario weights, from the training fold
        patterns, masks, pis, sym_meta, sym_erased, sym_wrong = [], [], [], [], [], []
        for d in train:
            refs, cache = references(d), load_cache(d, variant.reading)
            for f in FINGERS:
                reference, _ = refs[f]
                if reference is None:
                    continue
                enrolled = enroll(variant, fold, reference, cache[f]["obs"], record_material(d, f, "calibration"),
                                  DOMAINS.calibration_app)
                if enrolled is None:
                    continue
                mask = half_plane_masks(reference.template.points)
                for imp in PROBES:
                    attempt = cache[f]["reads"][f"{f}_{imp}"]
                    if not attempt["gate"]:
                        continue
                    read = attempt["poses"][0]
                    x = np.zeros(reference.count)
                    x[read["entry"]] = 1
                    patterns.append(x)
                    masks.append(mask)
                    pis.append(enrolled["pi"])
                    is_read, correct, _, regress, _ = symbol_reads(variant, fold, reference, cache[f]["obs"],
                                                                   enrolled, read)
                    eps = np.full(len(is_read), np.nan)
                    if is_read.any():
                        eps[is_read] = fold.byte_model.predict(np.array([r for r in regress if r is not None]))
                    for p, s in enumerate(enrolled["selection"]):
                        if is_read[p]:
                            sym_meta.append(s["meta"])
                            sym_erased.append(eps[p] > 0.5)
                            sym_wrong.append(not correct[p])
        weights = fit_mixture_weights(patterns, masks, pis)
        meta, erased, wrong = np.array(sym_meta), np.array(sym_erased), np.array(sym_wrong)
        edges = np.quantile(meta, np.linspace(0, 1, 11))
        law = []
        for b in range(10):
            sel = (meta >= edges[b]) & (meta <= edges[b + 1])
            a_b = float(erased[sel].mean()) if sel.any() else fold.law[0]
            kept = sel & ~erased
            law.append((a_b, float(wrong[kept].mean()) if kept.any() else fold.law[1]))
        refs, cache = references(test), load_cache(test, variant.reading)
        result = evaluate(variant, test, fold)
        rows = {(r["finger"], r["probe"]): r for r in result["rows"]}
        db_ece = []
        for f in FINGERS:
            reference, _ = refs[f]
            if reference is None:
                continue
            enrolled = enroll(variant, fold, reference, cache[f]["obs"], record_material(test, f, "evaluation"), APP_ID)
            if enrolled is None:
                continue
            n = enrolled["n"]
            mask = half_plane_masks(reference.template.points)
            c = mixture_coverage(weights, mask, enrolled["pi"])
            entry_symbols = [[] for _ in range(reference.count)]
            for s in enrolled["selection"]:
                b = int(np.clip(np.searchsorted(edges, s["meta"], side="right") - 1, 0, 9))
                entry_symbols[s["entry"]].append(law[b])
            p_mix = mixture_release_probability(weights, c, entry_symbols, k=16, n=n)
            p_ind = release_probability(enrolled["pi"], enrolled["counts"], fold.law[0], fold.law[1], k=16, n=n)
            for imp in PROBES:
                r = rows[(f, f"{f}_{imp}")]
                if not r["gate"]:
                    continue
                predictions["independent"].append(p_ind)
                predictions["mixture"].append(p_mix)
                observed.append(float(r["released"]))
        out["per_database"][test] = {"weights_full_overlap": float(weights[0])}

    def ece(p, y):
        p, y = np.asarray(p), np.asarray(y)
        order = np.argsort(p, kind="mergesort")
        return float(sum(len(b) / len(p) * abs(p[b].mean() - y[b].mean()) for b in np.array_split(order, 10)))
    out["ece_independent"] = ece(predictions["independent"], observed)
    out["ece_mixture"] = ece(predictions["mixture"], observed)
    out["mean_observed"] = float(np.mean(observed))
    out["mean_predicted"] = {k: float(np.mean(v)) for k, v in predictions.items()}
    out["attempts"] = len(observed)
    out["pass"] = bool(out["ece_mixture"] <= 0.5 * out["ece_independent"])
    bundle("D5", out)
    return out


# ============================================================================ D4
def stage_d4(pool):
    from engine import add_envelopes
    make_pflip, mode = adopted()
    make_env, _ = adopted(bits="envelope")
    if mode is None:
        return {"skipped": "no anchor reading adopted; R0 already uses envelope bits"}
    pflip, variants = run_fold_variants(make_pflip, pool)
    needed = {}
    for d, v in variants.items():
        for t in (d,) + training_databases(d):
            needed.setdefault(v.reading, set()).add(t)
    for reading, dbs in needed.items():
        add_envelopes(sorted(dbs), reading, pool)
    envelope, _ = run_fold_variants(make_env, pool)
    s_p, s_e = summarise(pflip), summarise(envelope)
    diff = compare_release(pflip, envelope)
    out = {"mode": mode, "pflip": s_p, "envelope": s_e, "pflip_minus_envelope": diff,
           "adopt_pflip": bool(diff["difference"] >= -0.01)}
    bundle("D4", out)
    return out


# ============================================================================ D6
def _geometry_matcher(enabled: bool = True):
    """Experiment-level switch, set explicitly in every job that compares templates:
    the matcher without the topology block (topology weight 0) or the release matcher."""
    from dataclasses import replace as _replace
    import sctc.config as config
    import sctc.matching.matcher as matcher
    matcher.DESCRIPTOR = _replace(config.DESCRIPTOR, topology_weight=0.0) if enabled else config.DESCRIPTOR


def _geometry_source_job(job):
    dataset_id, finger = job
    _geometry_matcher(True)
    from common import load_template, match_to_dict
    from sctc.enrollment.union import EnrollmentError, build_union_reference
    from sctc.matching.matcher import compare
    templates = [load_template(dataset_id, f"{finger}_{i}") for i in (1, 2, 3)]
    try:
        reference, failure = build_union_reference(templates), None
    except EnrollmentError as exc:
        reference, failure = None, str(exc)
    found = None
    if reference is not None:
        found = {f"{pf}_{i}": match_to_dict(compare(reference.template, load_template(dataset_id, f"{pf}_{i}")))
                 for pf in FINGERS for i in PROBES}
    return dataset_id, finger, (reference, failure), found


def _dense_job(job):
    dataset_id, chunk, geometry_only = job
    _geometry_matcher(geometry_only)
    from common import load_template
    from sctc.dataset import dense_pairs
    from sctc.matching.matcher import compare
    rows = []
    for left, right, genuine in dense_pairs(None)[chunk::14]:
        rows.append((bool(genuine), compare(load_template(dataset_id, left).without_envelope(),
                                            load_template(dataset_id, right).without_envelope()).score))
    return dataset_id, geometry_only, rows


def dense_eer(pool, geometry_only: bool) -> dict:
    from sctc.metrics import fvc_eer
    path = OUT / "verification" / f"dense_{'geometry' if geometry_only else 'full'}.json"
    if path.exists():
        return read_json(path)
    rows: dict = {}
    for d, _, part in pool.map(_dense_job, [(d, c, geometry_only) for d in DESIGN_DATABASES for c in range(14)]):
        rows.setdefault(d, []).extend(part)
    out = {}
    for d, values in rows.items():
        g = [s for gen, s in values if gen]
        i = [s for gen, s in values if not gen]
        out[d] = {"eer": fvc_eer(g, i)["eer"], "genuine": len(g), "impostor": len(i)}
    out["macro_eer"] = float(np.mean([v["eer"] for v in out.values()]))
    write_json(path, out)
    return out


def stage_d6(pool):
    import pickle
    from common import write_json as _write
    folder = OUT / "matcher_geometry"
    if not (folder / "matches" / f"{DESIGN_DATABASES[-1]}.json").exists():
        refs, found = {}, {}
        for d, f, ref, m in pool.map(_geometry_source_job, [(d, f) for d in DESIGN_DATABASES for f in FINGERS]):
            refs.setdefault(d, {})[f] = ref
            found.setdefault(d, {})[str(f)] = m
        for d in DESIGN_DATABASES:
            (folder / "references").mkdir(parents=True, exist_ok=True)
            (folder / "references" / f"{d}.pkl").write_bytes(pickle.dumps(refs[d]))
            _write(folder / "matches" / f"{d}.json", found[d])
    eer_full, eer_geom = dense_eer(pool, False), dense_eer(pool, True)
    make, mode = adopted()
    full, _ = run_fold_variants(make, pool)

    def make_geometry(d):
        v = make(d)
        from dataclasses import replace as _replace
        return _replace(v, name=v.name + "_48", reading=_replace(v.reading, topology=False, matcher="geometry",
                                                                 atom_radius=round(geometry_radius[d], 3)))
    geometry_radius = {d: atom_radius_for(training_databases(d), matcher="geometry")[0] for d in DESIGN_DATABASES}
    geometry, _ = run_fold_variants(make_geometry, pool)
    s_full, s_geom = summarise(full), summarise(geometry)
    diff = compare_release(geometry, full)
    out = {"mode": mode, "full": s_full, "geometry_only": s_geom, "release_difference_48_minus_80": diff,
           "eer_full": eer_full, "eer_geometry": eer_geom,
           "eer_difference": eer_geom["macro_eer"] - eer_full["macro_eer"],
           "remove_topology": bool(diff["difference"] >= -0.01
                                   and eer_geom["macro_eer"] - eer_full["macro_eer"] <= 0.005)}
    bundle("D6", out)
    return out


# ============================================================================ D11
def presence_model(train, matcher="full"):
    """Logistic model of P[minutia has a counterpart in another enrollment impression] on minutia quality."""
    from common import load_template
    from engine import references
    from sctc.logistic import fit_logistic
    from sctc.matching.pairing import blind_pairs
    q, y = [], []
    for d in train:
        refs = references(d, matcher)
        for f in FINGERS:
            reference, _ = refs[f]
            if reference is None:
                continue
            imps = {s: load_template(d, f"{f}_{s + 1}") for s in reference.transforms}
            for s, ts in reference.transforms.items():
                paired = np.zeros(imps[s].count, bool)
                for s2, t2 in reference.transforms.items():
                    if s2 == s:
                        continue
                    transform = t2.inverse().after(ts)                   # impression s -> impression s2
                    pairs = blind_pairs(imps[s2].points, imps[s2].angles, imps[s].points, imps[s].angles, transform)
                    paired[pairs[:, 1]] = True
                q.extend(imps[s].quality.tolist())
                y.extend(paired.astype(float).tolist())
    model = fit_logistic(np.array(q)[:, None], np.array(y))
    w0 = model.weights[0] - model.weights[1] * model.mean[0] / model.scale[0]
    w1 = model.weights[1] / model.scale[0]
    return (float(w0), float(w1)), float(np.mean(y))


def _drift_job(job):
    dataset_id, stem, reading_plain, reading_presence = job
    from common import load_template
    from sctc.descriptor.anchors import anchor_moments
    t = load_template(dataset_id, stem)
    if not t.valid:
        return dataset_id, stem, None
    seed = int(hashlib.sha256(f"{dataset_id}|{stem}|deletion".encode()).hexdigest()[:8], 16)
    keep = np.random.default_rng(seed).random(t.count) >= 0.2
    out = {}
    for name, reading in (("plain", reading_plain), ("presence", reading_presence)):
        full = anchor_moments(t.points[keep], t.angles[keep], t.points, t.angles, t.quality, r0=reading.r0,
                              atom_radius=reading.atom_radius, presence=reading.presence_of(t.quality))
        less = anchor_moments(t.points[keep], t.angles[keep], t.points[keep], t.angles[keep], t.quality[keep],
                              r0=reading.r0, atom_radius=reading.atom_radius,
                              presence=reading.presence_of(t.quality[keep]))
        out[name] = float(np.mean(np.linalg.norm(full - less, axis=1)))
    return dataset_id, stem, out


def stage_d11(pool):
    from dataclasses import replace as _replace
    make, mode = adopted()
    if mode is None:
        return {"skipped": "no anchor reading adopted"}
    presence = {d: presence_model(training_databases(d)) for d in DESIGN_DATABASES}

    def make_presence(d):
        v = make(d)
        return _replace(v, name=v.name + "_presence", reading=_replace(v.reading, presence=presence[d][0]))
    plain, _ = run_fold_variants(make, pool)
    with_presence, variants = run_fold_variants(make_presence, pool)
    jobs = [(d, f"{f}_{i}", make(d).reading, variants[d].reading) for d in DESIGN_DATABASES for f in FINGERS
            for i in range(1, 9)]
    drift = {"plain": [], "presence": []}
    for _, _, value in pool.map(_drift_job, jobs):
        if value:
            for k in drift:
                drift[k].append(value[k])
    mean_drift = {k: float(np.mean(v)) for k, v in drift.items()}
    reduction = 1 - mean_drift["presence"] / mean_drift["plain"]
    s_plain, s_presence = summarise(plain), summarise(with_presence)
    diff = compare_release(with_presence, plain)
    out = {"mode": mode, "presence_models": {d: {"w": list(v[0]), "base_rate": v[1]} for d, v in presence.items()},
           "deletion_drift": mean_drift, "drift_reduction": reduction, "plain": s_plain, "presence": s_presence,
           "release_difference": diff, "eer_note": "matcher unchanged; the presence law enters only the coding descriptor",
           "adopt": bool(reduction >= 0.2 and diff["difference"] >= -0.01)}
    bundle("D11", out)
    return out


# ============================================================================ D12 (addendum)
ADDENDUM = SCTC_ROOT / "internal" / "DESIGN_PROTOCOL_ADDENDUM_D12.md"


def addendum_digest() -> str:
    frozen = (SCTC_ROOT / "internal" / "DESIGN_PROTOCOL_ADDENDUM_D12.sha256").read_text().strip()
    actual = hashlib.sha256(ADDENDUM.read_bytes()).hexdigest()
    if frozen != actual:
        raise RuntimeError("DESIGN_PROTOCOL_ADDENDUM_D12.md differs from its frozen digest; refusing to run")
    return actual


def _evaluate_confidence_job(job):
    variant, test = job
    result = evaluate(variant, test, collect_confidence=True)
    fold = result.pop("fold")
    result["fold"] = {"tau_digest": hashlib.sha256(fold.tau.tobytes()).hexdigest(), "sigma0": fold.sigma0.tolist(),
                      "law": list(fold.law), "byte_model": fold.byte_model.to_dict() if fold.byte_model else None,
                      "symbol_error": fold.symbol_error.to_dict() if fold.symbol_error else None}
    return test, result


def _frontier(results):
    from evaluate import FRONTIER_K
    rows = [r for d in results.values() for r in d["rows"]]
    gen = [r for r in rows if r["genuine"]]
    imp = [r for r in rows if not r["genuine"] and r["enrolled"]]
    out = {}
    for i, k in enumerate(FRONTIER_K):
        out[k] = {"genuine_release": [sum(r.get("released_k", [False] * 5)[i] for r in gen), len(gen)],
                  "gate_passing_genuine_release": [sum(r.get("released_k", [False] * 5)[i] for r in gen if r["gate"]),
                                                   sum(1 for r in gen if r["gate"])],
                  "code_only_impostor": [sum(r["code_only_k"][i] for r in imp), len(imp)],
                  "genuine_release_no_gate": [sum(r.get("code_only_k", [False] * 5)[i] for r in gen), len(gen)]}
    return out


def _confidence_quintiles(results):
    out = {}
    for name, genuine in (("impostor", False), ("genuine", True)):
        conf = np.concatenate([c for d in results.values() for g, c, _ in d["confidence"] if g == genuine])
        ok = np.concatenate([k for d in results.values() for g, _, k in d["confidence"] if g == genuine])
        edges = np.quantile(conf, [0.2, 0.4, 0.6, 0.8])
        bins = np.digitize(conf, edges)
        out[name] = {"agreement_by_quintile": [float(ok[bins == b].mean()) for b in range(5)], "reads": int(len(ok))}
    return out


def stage_d12(pool):
    addendum_digest()
    d1 = read_json(OUT / "D1.json")
    radii = {d: v["s"] for d, v in d1["atom_radius"].items()}
    reference = read_json(RESULTS / "reference" / "summary.json")["arms"]
    base = reference["gate_passing_genuine_release"]
    make_pit = lambda d: anchor_variant("D12_pit", 12.0, radii[d], bits="pit", topology=False)        # noqa: E731
    make_plain = lambda d: anchor_variant("D12_context_pflip", 12.0, radii[d], bits="pflip", topology=False)  # noqa: E731
    variants = {d: make_pit(d) for d in DESIGN_DATABASES}
    needed = {}
    for d, v in variants.items():
        for t in (d,) + training_databases(d):
            needed.setdefault(v.reading, set()).add(t)
    for reading, dbs in needed.items():
        build_caches(sorted(dbs), reading, pool)
        list(pool.map(_population_job, [(t, reading) for t in sorted(dbs)]))
    out = {"addendum_sha256": addendum_digest(), "R0_gate_passing": base, "variants": {}}
    for name, make in (("pit", make_pit), ("context_pflip", make_plain)):
        results = dict(pool.map(_evaluate_confidence_job, [(make(d), d) for d in DESIGN_DATABASES]))
        s = summarise(results)
        rate = s["gate_passing_genuine_release"][0] / s["gate_passing_genuine_release"][1]
        out["variants"][name] = {"summary": s, "frontier": _frontier(results),
                                 "confidence_quintiles": _confidence_quintiles(results),
                                 "security": bool(s["code_only_impostor"][0] == 0 and s["impostor_S_p999"] <= 0),
                                 "utility": bool(rate >= base[0] / base[1])}
        for d in results.values():
            d.pop("confidence")
        _save_variant(make(DESIGN_DATABASES[0]), results)
    out["pass"] = out["variants"]["pit"]["security"] and out["variants"]["pit"]["utility"]
    bundle("D12", out)
    return out


# ============================================================================ baselines on the design editions (descriptive)
def stage_baselines(pool):
    """B0-B2 on the design editions (descriptive; informs the hypothesis margins, not a design decision)."""
    b1 = Variant("B1_fuzzy_commitment", Reading("matched"), "conventional", False, "none", "fixed48_rr", (0,))
    b2 = Variant("B2_reliable_bits", Reading("matched"), "envelope", False, "none", "fixed48_rel", (0,))
    reference = read_json(RESULTS / "reference" / "summary.json")["arms"]
    rows = [r for d in DESIGN_DATABASES for r in read_json(RESULTS / "reference" / "arms" / f"{d}.json")["rows"]]
    gen = [r for r in rows if r["genuine"]]
    out = {"SCTC_R0": reference,
           "B0_matcher_only": {"genuine_release": [sum(r["gate"] for r in gen), len(gen)],
                               "gate_on_impostor": [sum(r["gate"] for r in rows if not r["genuine"]),
                                                    sum(1 for r in rows if not r["genuine"])]}}
    for variant in (b1, b2):
        results = run_variant(variant, pool)
        _save_variant(variant, results)
        out[variant.name] = summarise(results)
    bundle("baselines_design", out)
    return out


STAGES = {"d0": stage_d0, "d9": stage_d9, "d10": stage_d10, "d1": stage_d1, "d2": stage_d2, "d3": stage_d3,
          "d12": stage_d12, "baselines": stage_baselines,
          "d4": stage_d4, "d5": stage_d5, "d6": stage_d6, "d11": stage_d11}

if __name__ == "__main__":
    protocol_digest()
    with ProcessPoolExecutor(WORKERS) as pool:
        for stage in sys.argv[1:]:
            t0 = time.perf_counter()
            value = STAGES[stage](pool)
            print(stage, f"{time.perf_counter() - t0:.0f}s", json.dumps(value, default=str)[:3000], flush=True)
