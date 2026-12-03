"""Every number the paper cites, computed from committed files, one JSON object per paper part.

    python scripts/paper_values.py <part>

Parts are named after the paper's tables and sections (method, protocol, table_I ... table_VII, results,
discussion). Inputs are the result bundles in results/, the package constants in sctc/config.py and the
organizer-reported FV-STD-1.0 indicators in data/fvc_ongoing/. Shares are printed as fractions (the paper prints
them as percentages); differences in percentage points are multiplied by 100. Nothing here reads the clock.
Run through `osaudit run` (see the Makefile), which records the provenance of each output file.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EVAL, DESIGN = ROOT / "results" / "evaluation", ROOT / "results" / "design"
EDITIONS = ("FVC2000", "FVC2002", "FVC2004")
DBS = tuple(f"{e}_DB{d}_B" for e in EDITIONS for d in range(1, 5))
CONFIGS = ("SCTC", "B0", "B2", "B1", "fixed48", "single_hard")
SCHEMA = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/audit-v1.json"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def pp(x: float) -> float:
    """A share difference in percentage points."""
    return 100.0 * x


def interval(d: dict) -> dict:
    return {"difference_pp": pp(d["difference"]), "low_pp": pp(d["low"]), "high_pp": pp(d["high"]),
            "low_pp_abs": abs(pp(d["low"])), "high_pp_abs": abs(pp(d["high"])), "difference_pp_abs": abs(pp(d["difference"]))}


def rate(pair) -> dict:
    return {"count": pair[0], "total": pair[1], "share": pair[0] / pair[1]}


# ------------------------------------------------------------------------------------------------- method
def method() -> dict:
    from dataclasses import asdict
    from sctc import config
    from sctc.coding.bits import DIMENSION, PAIRS, STRUCTURAL_ZERO
    from sctc.record import PAYLOAD_BYTES, TAG_BYTES, record_length
    out = {name: asdict(value) for name, value in (
        ("minutiae", config.MINUTIA), ("descriptor", config.DESCRIPTOR), ("matcher", config.MATCHER),
        ("views", config.VIEWS), ("enrollment", config.ENROLLMENT), ("code", config.CODE))}
    deg = 180.0 / math.pi
    m = config.MATCHER
    out["degrees"] = {k: round(v, 9) if isinstance(v, float) else v for k, v in {
                      "edge_angle_gate": m.edge_pose_angle_gate * deg, "pose_rotation_sigma": m.pose_rotation_sigma * deg,
                      "rotation_nms": m.hypothesis_rotation_nms * deg, "orientation_gate": m.orientation_gate * deg,
                      "edge_angle_sigma": m.edge_angle_sigma * deg,
                      "jitter_angle": config.VIEWS.jitter_angle_sigma * deg,
                      "track_angle": config.ENROLLMENT.track_angle_scale * deg,
                      "dedup_angle": config.ENROLLMENT.dedup_angle * deg,
                      "orientation_gate_pi_over": math.pi / m.orientation_gate,
                      "track_angle_pi_over": math.pi / config.ENROLLMENT.track_angle_scale,
                      "overlap_axes": [0, 90, 180, 270]}.items()}
    s = config.DESCRIPTOR.atom_radius
    atoms = [(0.0, 0.0), (s, 0.0), (-s, 0.0), (0.0, s), (0.0, -s)]
    diffs = {(round(t[0] - a[0], 9), round(t[1] - a[1], 9)) for a in atoms for t in atoms}
    counts = {}
    for a in atoms:
        for t in atoms:
            key = (round(t[0] - a[0], 9), round(t[1] - a[1], 9))
            counts[key] = counts.get(key, 0) + 1
    pair_counts = []
    for dj in diffs:
        for dl in diffs:
            pair_counts.append(sum(1 for a in atoms if (round(a[0] + dj[0], 9), round(a[1] + dj[1], 9)) in
                                   {(round(x, 9), round(y, 9)) for x, y in atoms}
                                   and (round(a[0] + dl[0], 9), round(a[1] + dl[1], 9)) in
                                   {(round(x, 9), round(y, 9)) for x, y in atoms}))
    out["displacement_law"] = {
        "atoms": len(atoms), "atom_radius_squared": s * s, "sigma": math.sqrt(2 * s * s / 5),
        "variance_ratio": [2, 5], "difference_set_size": len(diffs), "rank_jump_bound": len(diffs) ** 2,
        "kappa_rad": max(counts.values()) / len(atoms) ** 2, "kappa_rad_denominator": len(atoms),
        "kappa_rank": max(pair_counts) / len(atoms) ** 3, "kappa_rank_denominator": len(atoms) ** 2,
        "joint_probability_denominator": len(atoms) ** 3, "pair_count_bound": max(pair_counts),
        "reach_extra": 2, "normalisation_bound_factor": 2,
        "channels": 2 * len(config.DESCRIPTOR.radial_centers) * len(config.DESCRIPTOR.angular_harmonics)
        * len(config.DESCRIPTOR.orientation_harmonics) // 2,
        "dimension": DIMENSION, "component_pairs": len(PAIRS), "structural_zeros": list(STRUCTURAL_ZERO),
        "norm_floor_exponent": 12}
    out["coding"] = {
        "symbol_bits": 8, "field_bits": 8, "field_size": 256, "secret_bytes": config.CODE.k, "secret_bits": 8 * config.CODE.k,
        "released_key_bits": 256, "released_key_bytes": 32, "subkeys": 4, "subkey_material_bytes": 128,
        "salt_bytes": 16, "nonce_bytes": 12, "revocation_nonce_bytes": 16, "tag_bytes": TAG_BYTES,
        "payload_bytes": PAYLOAD_BYTES, "record_bytes": record_length(), "primitive_polynomial_exponents": [8, 4, 3, 2],
        "generator": 2, "first_root_exponent": 0, "max_bits_per_entry": 32, "max_symbols_per_entry": 4,
        "retention_threshold": config.CODE.retain_threshold, "inverse_retention": 1 / config.CODE.retain_threshold,
        "uniform_byte_agreement": 1 / 256, "uniform_byte_exponent": 8, "candidate_pool": config.CODE.pool,
        "keyed_label_bits": 128, "hmac_bits": 256, "aes_key_bits": 256}
    out["models"] = {"survival_features": 8, "byte_error_regressors": 6, "ridge_lambda": 1, "confidence_floor_exponent": 3,
                     "views": 17, "views_per_kind": 4, "strain_percent": 4, "overlap_percent": 70,
                     "deletion_floor": 0.04, "deletion_weight": 0.28, "jitter_px": 3, "jitter_deg": 8,
                     "jitter_quality_offset": 1.1, "quantiles": [0.1, 0.9], "track_position_scale_px": 8,
                     "observations": 3, "kappa_index_base": 1}
    out["mathematics"] = {"ternary": [1, 0, -1], "decodability_factor": 2, "half": 0.5,
                          "selection_candidates_examples": [1, 2], "eight_bits": 8, "tilt_factor": 2}
    return out


# ------------------------------------------------------------------------------------------------- protocol
def protocol() -> dict:
    s = load(EVAL / "summary.json")
    adm = s["admission"]
    return {
        "editions": [2000, 2002, 2004], "databases": len(DBS), "fingers_per_database": 10, "impressions": 8,
        "images": 80 * len(DBS), "dpi": {d: adm[d]["dpi"] for d in DBS},
        "ghost_images": {"finger": 110, "impressions": [1, 3]},
        "triplets": [[1, 2, 3], [4, 5, 6], [1, 4, 7], [2, 5, 8]], "probes_per_finger": 5,
        "genuine_per_database_triplet": 50, "impostor_per_database_triplet": 450, "genuine_per_edition": 800,
        "impostor_per_edition": 7200, "impostor_excluded": 90, "impostor_total": s["all_databases"]["impostor_attempts"],
        "calibration_models": 48, "other_databases": 3, "bootstrap_draws": 2000, "seed": 20261118,
        "dense_genuine_pairs": 280, "dense_impostor_pairs": 2880, "ece_bins": 8, "rule_of_three": 3,
        "operating_points_share": [0.01, 0.001, 0.0001], "confidence": 0.95, "alpha": 0.05,
        "margins": {"H1_pp": 10, "H2_pp": 10, "H3_share": 0.001, "H4_pp": 1.0},
        "safety": {"S1_share": 0.02, "S1_records": 9, "records": 480},
        "design": {"genuine_attempts": 400, "descriptor_components": 80, "persistence_block": 32, "rch_components": 48},
        "evaluation_impostor_records_failed": 2}


# ------------------------------------------------------------------------------------------------- tables
def table_I() -> dict:
    from sctc import config
    return {"rs_length_fixed": 48, "message_bytes": config.CODE.k, "n_min": config.CODE.min_symbols,
            "n_max": config.CODE.budget, "zero_threshold_bits": 32, "min_entries_fixed": 12}


def hypotheses(block: dict) -> dict:
    out = {h: interval(block[h]) for h in ("H1", "H2")}
    out["H1"].update(wins=block["H1"]["wins"], losses=block["H1"]["losses"], sign_test_p=block["H1"]["sign_test_p"])
    out["H2"].update(wins=block["H2"]["wins"], losses=block["H2"]["losses"], sign_test_p=block["H2"]["sign_test_p"])
    out["H3"] = {"releases": block["H3"]["impostor_releases"], "attempts": block["H3"]["attempts"],
                 "upper_share": block["H3"]["upper_one_sided_95"]}
    h4 = block["H4"]
    out["H4"] = {"difference_pp": pp(h4["difference"]), "low_pp": pp(h4["low"]), "high_pp": pp(h4["high"]),
                 "difference_pp_abs": abs(pp(h4["difference"])), "low_pp_abs": abs(pp(h4["low"])),
                 "high_pp_abs": abs(pp(h4["high"])), "macro_eer_sctc": h4["macro_eer_sctc"],
                 "macro_eer_bozorth3": h4["macro_eer_bozorth3"]}
    return out


def table_II() -> dict:
    s = load(EVAL / "summary.json")
    out = {"FVC2004": hypotheses(s["primary_FVC2004"]), "all": hypotheses(s["all_databases"])}
    for e in ("FVC2000", "FVC2002"):
        out[e] = hypotheses(s["per_edition"][e])
    return out


def table_III() -> dict:
    s = load(EVAL / "summary.json")
    out = {}
    for scope, block in [*((e, s["per_edition"][e]) for e in EDITIONS), ("all", s["all_databases"])]:
        out[scope] = {"release": {c: rate(block["release"][c]) for c in CONFIGS},
                      "impostor_gate_on": {c: rate(block["impostor_gate_on"][c]) for c in CONFIGS},
                      "impostor_gate_bypassed": {c: rate(block["impostor_gate_bypassed"][c])
                                                 for c in block["impostor_gate_bypassed"]},
                      "sctc_minus_b2_pp": pp(block["release"]["SCTC"][0] / 800 - block["release"]["B2"][0] / 800)
                      if scope != "all" else pp((block["release"]["SCTC"][0] - block["release"]["B2"][0]) / 2400)}
    return out


def table_IV() -> dict:
    s = load(EVAL / "summary.json")
    out = {}
    for d in DBS:
        x = s["per_database"][d]
        rel = {c: x["release"][c][0] for c in ("SCTC", "B0", "B2", "B1")}
        out[d] = {"release": rel,
                  "gap_to_B0_pp": pp((rel["B0"] - rel["SCTC"]) / 200), "eer_sctc": x["sctc_eer"],
                  "eer_bozorth3": x["bozorth3_eer"], "FMR100": x["sctc_operating_points"]["FMR100"],
                  "ZeroFMR": x["sctc_operating_points"]["ZeroFMR"]}
    out["genuine_per_database"] = 200
    out["databases_within_2pp_of_B0"] = sum(1 for d in DBS if out[d]["gap_to_B0_pp"] <= 2.0)
    out["databases_sctc_beats_bozorth3"] = sum(1 for d in DBS if out[d]["eer_sctc"] < out[d]["eer_bozorth3"])
    return out


def table_V() -> dict:
    d9, d10, d1 = load(DESIGN / "D9.json"), load(DESIGN / "D10.json"), load(DESIGN / "D1.json")
    d2, d5, d6, d12 = (load(DESIGN / f"{n}.json") for n in ("D2", "D5", "D6", "D12"))
    return {
        "selection_law": {"slope": d9["slope"], "spearman_bins": d9["spearman_bins"], "bins": len(d9["bins"]),
                          "bits": d9["bits"], "spearman_bits": d9["spearman_bits"], "mean_predicted": d9["mean_predicted"],
                          "mean_measured": d9["mean_measured"], "rule_slope": [0.7, 1.3], "rule_spearman": 0.5,
                          "underprediction": d9["mean_measured"] - d9["mean_predicted"],
                          "q_weights": [0.75, 0.25], "q_blocks": [48, 32]},
        "blind_pairing": {"impostor_agreement": d10["D10a_blind_pairs"]["summary"]["impostor_read_agreement"],
                          "reference_agreement": d10["R0"]["impostor_read_agreement"],
                          "coincident_share": coincident(d10["D10a_blind_pairs"]["summary"]["impostor_agreement_by_class"]),
                          "release_rule_pp": 2},
        "transfer_constrained": {"impostor_agreement": d10["D10b_transfer"]["summary"]["impostor_read_agreement"],
                                 "genuine_release": d10["D10b_transfer"]["summary"]["genuine_release"]},
        "anchors": {"code_only": d1["grid"]["12"]["summary"]["code_only_impostor"],
                    "agreement_range": [min(d1["grid"][r]["summary"]["impostor_read_agreement"] for r in d1["grid"]),
                                        d12["variants"]["pit"]["summary"]["impostor_read_agreement"]]},
        "probe_only_retention": interval(d2["release_difference"]) | {"rule_pp": 1},
        "overlap_mixture": {"ece_independent": d5["ece_independent"], "ece_mixture": d5["ece_mixture"]},
        "persistence_block": interval(d6["release_difference_48_minus_80"]) | {
            "eer_difference_pp": pp(d6["eer_difference"]), "rule_release_pp": 1, "rule_eer_pp": 0.5,
            "components": [48, 80]},
        "rank_transformed": {"code_only": d12["variants"]["pit"]["summary"]["code_only_impostor"],
                             "quintiles": d12["variants"]["pit"]["confidence_quintiles"]["impostor"]["agreement_by_quintile"]},
        "design_genuine_attempts": 400, "triplet": [1, 2, 3]}


def table_VI() -> dict:
    f = load(ROOT / "data" / "fvc_ongoing" / "fv_std_1_0.json")
    acc = {k: v / 100 for k, v in f["accuracy_percent"].items()}
    return {"benchmark": f["benchmark"], "accuracy_share": acc, "failures_share": f["failures_percent"],
            "time_ms": f["time_ms"], "memory": f["memory"], "limits": f["limits"],
            "fnmr_growth_pp": f["accuracy_percent"]["FMR10000"] - f["accuracy_percent"]["FMR100"],
            "fmr_ratio": 100, "min_correspondences": 4}


def table_VII() -> dict:
    return {"equations": 44, "mapping": "Appendix D of the paper; see sctc/ for the functions"}


# ------------------------------------------------------------------------------------------------- text
def results() -> dict:
    s = load(EVAL / "summary.json")
    prim = load(EVAL / "protected_primary.json")
    rows, recs = prim["rows"], prim["records"]
    gen = [r for r in rows if r["genuine"]]
    imp = [r for r in rows if not r["genuine"]]
    stages = {}
    for e in (*EDITIONS, "all"):
        sel = [r for r in gen if e == "all" or r["db"].startswith(e)]
        stages[e] = {k: sum(r["stage"] == k for r in sel) for k in ("accepted", "gate", "decoder", "enrollment")}
    gate_pass = [r for r in gen if r.get("gate")]
    ns = [r["n"] for r in recs if r.get("n")]
    entries = [r["entries"] for r in recs if r.get("entries")]

    def agree(rs, a, b):
        num = sum(r["symbols"][a] for r in rs if r.get("symbols"))
        den = sum(r["symbols"][b] for r in rs if r.get("symbols"))
        return {"share": num / den, "reads": den}
    import numpy as np
    S_imp = np.array([r["symbols"]["S"] for r in imp if r.get("symbols")])
    S_gen = np.array([r["symbols"]["S"] for r in gen if r.get("symbols")])
    frontier = {k: {"impostor_bypassed": int(sum(r["symbols"]["frontier"][j] for r in imp if r.get("symbols"))),
                    "genuine_gate_on": int(sum(bool(r.get("gate")) and r["symbols"]["frontier"][j]
                                               for r in gen if r.get("symbols")))}
                for j, k in enumerate((16, 24, 32, 40, 48))}
    cells, total = {}, 0
    for r in imp:
        if r.get("reference"):
            key = (r["db"], r["finger"], r["probe"].split("_")[0])
            cells.setdefault(key, 0)
            cells[key] += int(r["SCTC_code_only"])
    releases = sorted(cells.values(), reverse=True)
    top = releases[: len(cells) // 20]
    recmap = {(r["db"], r["finger"], r["triplet"]): r for r in recs}
    pred = [recmap[(r["db"], r["finger"], r["triplet"])]["predicted"] for r in gate_pass]
    obs = [float(r["SCTC"]) for r in gate_pass]
    order = np.argsort(pred)
    parts = np.array_split(order, 8)
    pred_a, obs_a = np.array(pred), np.array(obs)
    ece = float(sum(len(p) / len(pred) * abs(pred_a[p].mean() - obs_a[p].mean()) for p in parts))
    models = [load(p) for p in sorted((EVAL / "models" / "primary").glob("*.json"))]
    law_a = [m["law"]["a"] for m in models]
    law_e = [m["law"]["eps"] for m in models]
    ver = load(EVAL / "verification.json")
    dense_imp = [r[3] for d in ver["sctc"].values() for r in d if not r[2]]
    dense_gen = [r[3] for d in ver["sctc"].values() for r in d if r[2]]
    dec = [r["seconds_decoding"] * 1000 for r in rows if r.get("seconds_decoding") is not None]
    cod = [r["seconds_coding"] * 1000 for r in recs if r.get("seconds_coding")]
    match_ms = [r[4] * 1000 for d in ver["sctc"].values() for r in d]
    theory = load(ROOT / "results" / "theory_checks.json")["checks"]
    parity = load(ROOT / "results" / "fvc" / "parity.json")["summary"]
    abl_all, abl_04, abl123 = s["all_databases"]["ablations"], s["primary_FVC2004"]["ablations"], s["ablations_123"]
    return {
        "verification": {"rch_enumeration_error": mantissa(theory["T1"]["value"]["max_abs_error"]),
                         "release_law_error_mantissa": mantissa(theory["R2"]["value"]["enumeration_max_error"]),
                         "concomitant_gap_bound": math.ceil(theory["SEL"]["value"]["S1"]["max_bin_gap"] * 1000) / 1000,
                         "release_law_error": theory["R2"]["value"]["enumeration_max_error"],
                         "concomitant_gap": theory["SEL"]["value"]["S1"]["max_bin_gap"],
                         "tilted_law_error": theory["SEL"]["value"]["S4"]["max_abs_error"],
                         "tilted_dimensions": [44, 80], "tilted_candidates": [5, 20],
                         "decision_checked_attempts": sum(1 for r in rows if r.get("symbols"))},
        "hypothesis_text": {"FVC2004_releases": s["primary_FVC2004"]["release"],
                            "sctc_interval_pp": [pp(x) for x in s["primary_FVC2004"]["release_interval"]["SCTC"]],
                            "sign_test_p": [mantissa(s["primary_FVC2004"]["H1"]["sign_test_p"]),
                                            mantissa(s["primary_FVC2004"]["H2"]["sign_test_p"])],
                            "margin_ratio": s["primary_FVC2004"]["H1"]["difference"] / 0.10,
                            "FVC2000_H2_low_pp_abs": abs(pp(s["per_edition"]["FVC2000"]["H2"]["low"])),
                            "FVC2000_H4_high_pp": pp(s["per_edition"]["FVC2000"]["H4"]["high"])},
        "database_level": {"release_share_min": min(s["per_database"][d]["release"]["SCTC"][0] for d in DBS) / 200,
                           "release_share_max": max(s["per_database"][d]["release"]["SCTC"][0] for d in DBS) / 200,
                           "gap_to_B0_pp": {d: pp((s["per_database"][d]["release"]["B0"][0]
                                                   - s["per_database"][d]["release"]["SCTC"][0]) / 200) for d in DBS},
                           "heatmap": {"pairs": len(cells), "pairs_with_release": sum(1 for v in cells.values() if v),
                                       "releases": sum(releases), "top_share": sum(top) / sum(releases),
                                       "top_fraction": 1 / 20, "pairs_at_least_10": sum(1 for v in releases if v >= 10),
                                       "attempts_per_pair": 20, "triplets": 4, "probes": 5}},
        "ablations": {"fixed48": interval(abl_all["fixed48"]) | {"losses": abl_all["fixed48"]["losses"]},
                      "single_hard": interval(abl_all["single_hard"]) | {"losses": abl_all["single_hard"]["losses"]},
                      "FVC2004": {"fixed48_pp": abs(pp(abl_04["fixed48"]["difference"])),
                                  "single_hard_pp": abs(pp(abl_04["single_hard"]["difference"]))},
                      "tracks": interval(abl123["tracks"]) | {"wins": abl123["tracks"]["wins"],
                                                              "losses": abl123["tracks"]["losses"],
                                                              "sign_test_p": mantissa(abl123["tracks"]["sign_test_p"])},
                      "hard": interval(abl123["hard"]) | {"wins": abl123["hard"]["wins"], "losses": abl123["hard"]["losses"]}},
        "failure": {"stages": stages, "genuine": len(gen), "gate_passing": len(gate_pass),
                    "released_given_gate": sum(r["SCTC"] for r in gate_pass) / len(gate_pass),
                    "n": {"min": min(ns), "max": max(ns), "median": statistics.median(ns),
                          "at_field_limit": sum(1 for n in ns if n == 255), "records": len(ns)},
                    "entries": {"min": min(entries), "max": max(entries), "median": statistics.median(entries)},
                    "law_a": [min(law_a), max(law_a)], "law_eps": [min(law_e), max(law_e)], "folds": len(models),
                    "calibration": {"mean_predicted": float(pred_a.mean()), "observed": float(obs_a.mean()), "ece": ece,
                                    "bins": 8}},
        "verification_accuracy": {"images": 960, "ghosts": 2, "dense_impostor_scores": len(dense_imp),
                                  "impostor_at_gate": int(sum(v >= 0.47 for v in dense_imp)),
                                  "genuine_at_gate_share": float(np.mean(np.array(dense_gen) >= 0.47)),
                                  "fmr100_min": min(s["per_database"][d]["sctc_operating_points"]["FMR100"] for d in DBS),
                                  "fmr100_max": max(s["per_database"][d]["sctc_operating_points"]["FMR100"] for d in DBS)},
        "code_layer": {"impostor_read": agree(imp, "read_correct", "read"),
                       "impostor_retained": agree(imp, "retained_correct", "retained"),
                       "genuine_read": agree(gen, "read_correct", "read"),
                       "genuine_retained": agree(gen, "retained_correct", "retained"),
                       "S_impostor": {"median": float(np.median(S_imp)), "median_abs": abs(float(np.median(S_imp))),
                                      "p99": float(np.percentile(S_imp, 99)), "p999": float(np.percentile(S_imp, 99.9)),
                                      "max": int(S_imp.max())},
                       "S_genuine_median": float(np.median(S_gen)),
                       "frontier": frontier, "uniform_byte_share": 1 / 256,
                       "ratio_to_uniform": agree(imp, "read_correct", "read")["share"] * 256,
                       "bypassed_share": s["all_databases"]["impostor_gate_bypassed"]["SCTC"][0] / 21510,
                       "genuine_cost_share_at_k48": 1 - frontier[48]["genuine_gate_on"] / frontier[16]["genuine_gate_on"]},
        "runtime": {"match_ms_median": statistics.median(match_ms), "coding_ms_median_rounded": round(statistics.median(cod)),
                    "match_ms_p95": float(np.percentile(match_ms, 95)),
                    "decode_ms_median": statistics.median(dec), "decode_ms_p95": float(np.percentile(dec, 95)),
                    "coding_ms_median": statistics.median(cod), "windows": 11, "record_bytes": 44181,
                    "versions": versions(),
                    "records": len(ns), "failed_records": 2, "failed_share": 2 / 480},
        "fvc_programs": {"images": parity["images"], "dense_pairs": parity["dense_pairs"],
                         "pairs_over_1e-9": parity["pairs_over_1e-9"]},
    }


def discussion() -> dict:
    s = load(EVAL / "summary.json")
    f = load(ROOT / "data" / "fvc_ongoing" / "fv_std_1_0.json")
    a = s["all_databases"]
    return {"b0_gap_pp": [abs(pp(s["primary_FVC2004"]["H2"]["difference"])), abs(pp(a["H2"]["difference"]))],
            "decoder_failures": [s["primary_FVC2004"]["release"]["B0"][0] - s["primary_FVC2004"]["release"]["SCTC"][0],
                                 a["release"]["B0"][0] - a["release"]["SCTC"][0]],
            "gain_over_b2_pp": [pp(s["primary_FVC2004"]["H1"]["difference"]), pp(a["H1"]["difference"])],
            "bypassed_share_k16": a["impostor_gate_bypassed"]["SCTC"][0] / a["impostor_gate_bypassed"]["SCTC"][1],
            "b2_bypassed": a["impostor_gate_bypassed"]["B2"], "gated_upper_share": a["H3"]["upper_one_sided_95"],
            "fv_std_eer_share": f["accuracy_percent"]["EER"] / 100, "fv_std_fmr1000_share": f["accuracy_percent"]["FMR1000"] / 100}


def mantissa(x: float) -> dict:
    """A value printed in scientific notation: its mantissa and the magnitude of its exponent."""
    exponent = math.floor(math.log10(abs(x)))
    return {"value": x, "mantissa": x / 10 ** exponent, "exponent_abs": abs(exponent)}


def versions() -> dict:
    """Major.minor versions of the runtime recorded in the evaluation bundle."""
    ident = load(EVAL / "summary.json")["identity"]
    out = {"python": float(".".join(ident["python"].split(".")[:2]))}
    for name, version in ident["packages"].items():
        out[name] = float(".".join(version.split(".")[:2]))
    return out


def coincident(by_class: dict) -> float:
    """Share of blind-pairing impostor reads at pairs the matcher also chose (matched / all read)."""
    matched, other = by_class["matched"][0], by_class["covered_unmatched"][0]
    return matched / (matched + other)


PARTS = {f.__name__: f for f in (method, protocol, table_I, table_II, table_III, table_IV, table_V, table_VI, table_VII,
                                 results, discussion)}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in PARTS:
        raise SystemExit(f"usage: python scripts/paper_values.py {{{'|'.join(PARTS)}}}")
    print(json.dumps(PARTS[sys.argv[1]](), indent=1, default=float))
