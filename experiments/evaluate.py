"""Fold-dependent layer of the design-diagnostic engine (see engine.py).

Leave-one-database-out statistics, enrollment of test records, symbol
decisions, retention and the exact release decision.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from common import APP_ID, edition_of, record_material
from engine import FINGERS, PROBES, VALID_PAIRS, Variant, load_cache, population_descriptors, references
from sctc.coding.bits import DIMENSION, PAIR_A, PAIR_B, PAIRS, enrollment_bit, keyed_pool, pack, population_median_table, \
    stability_margin
from sctc.coding.reliability import family, predictive_flip, sigma0_from_differences
from sctc.coding.release import release_probability
from sctc.config import CODE
from sctc.keys import DOMAINS, entry_label, key_material
from sctc.logistic import LogisticModel, fit_logistic

DESIGN_DATABASES = tuple(f"{e}_DB{d}_B" for e in ("FVC2000", "FVC2002") for d in range(1, 5))


@dataclass
class Fold:
    test: str
    train: tuple
    tau: np.ndarray
    sigma0: np.ndarray
    survival: object = None
    symbol_error: object = None
    byte_model: object = None
    law: tuple = (0.0, 0.1)
    theta: float = 0.0
    population: object = None
    quantiles: object = None          # (pairs, 65) population quantiles of y for probability-integral bits (D12)


def training_databases(test: str) -> tuple:
    return tuple(d for d in DESIGN_DATABASES if edition_of(d) == edition_of(test) and d != test)


PIT_PROBABILITIES = (np.arange(65) + 0.5) / 65
FRONTIER_K = (16, 24, 32, 40, 48)


def normal_scores(y, cols, table):
    """D12: v = Phi^-1(F_c(y)) with F_c the piecewise-linear population CDF through 65 quantiles of pair c.

    ``y`` has shape (..., C) for the pair columns ``cols``; below the first quantile F = p_0 and above the
    last F = p_64, so |v| <= 2.42.  The median maps to v = 0, so the bit 1[v > 0] equals 1[y > tau].
    """
    from scipy.stats import norm
    y = np.asarray(y, float)
    q = np.broadcast_to(table[np.asarray(cols)], y.shape + (65,))
    count = (y[..., None] >= q).sum(axis=-1)
    k = np.clip(count, 1, 64)
    lo = np.take_along_axis(q, (k - 1)[..., None], axis=-1)[..., 0]
    hi = np.take_along_axis(q, k[..., None], axis=-1)[..., 0]
    frac = np.clip(np.where(hi > lo, (y - lo) / np.where(hi > lo, hi - lo, 1.0), 0.5), 0.0, 1.0)
    p = PIT_PROBABILITIES[k - 1] + frac * (PIT_PROBABILITIES[k] - PIT_PROBABILITIES[k - 1])
    p = np.where(count == 0, PIT_PROBABILITIES[0], np.where(count >= 65, PIT_PROBABILITIES[-1], p))
    return np.clip(norm.ppf(p), -4.0, 4.0)


def fast_release(correct, erased, eps, n, k=CODE.k, schedule=CODE.schedule) -> bool:
    """Exact errors-and-erasures decision of the GMD schedule (DESIGN_PROTOCOL section 0)."""
    base = np.flatnonzero(erased)
    retained = np.flatnonzero(~erased)
    order = retained[np.lexsort((retained, -np.nan_to_num(eps[retained], nan=0.0)))]
    for t in schedule:
        s = len(base) + min(t, len(order))
        if s > n - k:
            break
        e = int(np.sum(~correct[order[t:]]))
        if 2 * e + s <= n - k:
            return True
    return False


# ============================================================================ enrollment
_POOLS: dict = {}


def _keys_and_labels(material, reference, app):
    keys = key_material(material["app_key"], material["salt"], app)
    return keys, [entry_label(keys.pair, e) for e in reference.entry_ids]


def _pool(keys, salt, label):
    """The release keyed candidate pool (Eq. C1) over the 48-D descriptor."""
    key = (keys.pair, salt, label)
    if key not in _POOLS:
        _POOLS[key] = keyed_pool(keys.pair, salt, label)
    return _POOLS[key]


def candidate_symbols(variant: Variant, fold: Fold, reference, obs, material, app, envelope=None):
    """Per entry: candidate symbols [(pairs, enrolled bits, meta)] in selection order (at most 4)."""
    keys, labels = _keys_and_labels(material, reference, app)
    out = []
    if variant.transfer:
        sigma_theta, t_matrix = fold.population.tilted(fold.theta)
    for i in range(reference.count):
        pool = _pool(keys, material["salt"], labels[i])
        if variant.bits == "conventional":
            from sctc.keys import candidate_order
            lower, upper = reference.template.lower[i], reference.template.upper[i]
            chosen = []
            for a, b, c in candidate_order(keys.pair, material["salt"], labels[i], DIMENSION):
                bit = enrollment_bit(lower, upper, a, b, 0.0)
                if bit is not None:
                    chosen.append(((a, b, c), bit, stability_margin(lower, upper, a, b, 0.0)))
                    if len(chosen) == CODE.bits_per_symbol * CODE.max_symbols_per_entry:
                        break
            out.append([([g[0] for g in chosen[s * 8:(s + 1) * 8]], np.array([g[1] for g in chosen[s * 8:(s + 1) * 8]]),
                         float(np.mean([g[2] for g in chosen[s * 8:(s + 1) * 8]]))) for s in range(len(chosen) // 8)])
            continue
        if variant.bits == "envelope":
            if envelope is None:
                lower, upper = reference.template.lower[i], reference.template.upper[i]
            else:
                lower, upper = envelope[0][i], envelope[1][i]
            if variant.transfer:
                f = reference.template.geometry[i]
                response = t_matrix @ (f - fold.population.mu)
            stable = []
            for rank, (a, b, c) in enumerate(pool):
                bit = enrollment_bit(lower, upper, a, b, float(fold.tau[c]))
                if bit is None:
                    continue
                if variant.transfer:
                    sd = math.sqrt(max(sigma_theta[a, a] + sigma_theta[b, b] - 2 * sigma_theta[a, b], 1e-300))
                    if (2 * bit - 1) * (response[a] - response[b]) / sd > 0:
                        continue
                stable.append((-stability_margin(lower, upper, a, b, float(fold.tau[c])), rank, (a, b, c), bit))
            stable.sort(key=lambda x: (x[0], x[1]))
            chosen = stable[:CODE.bits_per_symbol * CODE.max_symbols_per_entry]
            out.append([([g[2] for g in chosen[s * 8:(s + 1) * 8]], np.array([g[3] for g in chosen[s * 8:(s + 1) * 8]]),
                         float(np.mean([-g[0] for g in chosen[s * 8:(s + 1) * 8]]))) for s in range(len(chosen) // 8)])
        else:
            y_obs = obs[i]
            if not len(y_obs):
                out.append([])
                continue
            a = np.array([p[0] for p in pool])
            b = np.array([p[1] for p in pool])
            c = np.array([p[2] for p in pool])
            if variant.bits == "pit":
                scores = normal_scores(y_obs[:, a] - y_obs[:, b], c, fold.quantiles)
                values, p_flip = predictive_flip(scores, np.zeros(len(c)), fold.sigma0[family(a, b)])
            else:
                values, p_flip = predictive_flip(y_obs[:, a] - y_obs[:, b], fold.tau[c], fold.sigma0[family(a, b)])
            order = np.lexsort((np.arange(len(pool)), p_flip))[:CODE.bits_per_symbol * CODE.max_symbols_per_entry]
            symbols = []
            for s in range(len(order) // 8):
                idx = order[s * 8:(s + 1) * 8]
                x = float(np.sum(-np.log1p(-np.clip(p_flip[idx], 0.0, 1 - 1e-12))))
                symbols.append(([pool[j] for j in idx], values[idx], x))
            out.append(symbols)
    return labels, out


def enroll(variant: Variant, fold: Fold, reference, obs, material, app, *, all_candidates=False, envelope=None):
    """Selection, allocation and enrolled symbols; None on enrollment failure."""
    labels, candidates = candidate_symbols(variant, fold, reference, obs, material, app, envelope)
    if variant.bits in ("pflip", "pit") and not all_candidates:
        kept = []
        for symbols in candidates:
            if not symbols:
                kept.append([])
                continue
            eps = fold.symbol_error.predict(np.array([[s[2]] for s in symbols]))
            n_ok = 0
            while n_ok < len(symbols) and eps[n_ok] <= CODE.retain_threshold:
                n_ok += 1
            kept.append([(s[0], s[1], float(e)) for s, e in zip(symbols[:n_ok], eps[:n_ok])])
        candidates = kept
    pi = fold.survival.predict(reference.features)
    capacity = [len(s) for s in candidates]
    if all_candidates:
        counts = {labels[i]: capacity[i] for i in range(reference.count)}
    elif variant.length in ("fixed48_rr", "fixed48_rel"):
        counts = {label: 0 for label in labels}
        cap = [min(CODE.max_symbols_per_entry, c) for c in capacity]
        if sum(cap) < 48 or sum(1 for c in cap if c) < 12:
            return None
        total = 0
        if variant.length == "fixed48_rr":
            order = sorted(range(reference.count), key=lambda i: labels[i])
            for ordinal in range(CODE.max_symbols_per_entry):
                for i in order:
                    if ordinal < cap[i] and total < 48:
                        counts[labels[i]] += 1
                        total += 1
        else:
            for i in sorted(range(reference.count), key=lambda i: (-pi[i], labels[i])):
                take = min(cap[i], 48 - total)
                if take > 0:
                    counts[labels[i]] = take
                    total += take
        if sum(1 for v in counts.values() if v) < 12:
            return None
    else:
        order = sorted(range(reference.count), key=lambda i: (-pi[i], labels[i]))
        counts, total = {label: 0 for label in labels}, 0
        for i in order:
            take = min(CODE.max_symbols_per_entry, capacity[i], CODE.budget - total)
            if take <= 0:
                continue
            counts[labels[i]] = take
            total += take
        if total < CODE.min_symbols:
            return None
    order = sorted(range(reference.count), key=lambda i: labels[i])
    selection = []
    for ordinal in range(CODE.max_symbols_per_entry):
        for i in order:
            if ordinal < counts[labels[i]]:
                pairs, bits, meta = candidates[i][ordinal]
                selection.append({"entry": i, "pairs": pairs, "bits": np.asarray(bits, int), "byte": pack(bits),
                                  "meta": meta, "ordinal": ordinal})
    b = np.array([counts[label] for label in labels])
    n = int(b.sum())
    predicted = release_probability(pi, b, fold.law[0], fold.law[1], k=CODE.k, n=n) \
        if not all_candidates and n >= CODE.min_symbols else float("nan")
    return {"selection": selection, "pi": pi, "n": n, "labels": labels, "counts": b, "predicted": predicted}


# ============================================================================ probe decisions
def symbol_reads(variant: Variant, fold: Fold, reference, obs, enrolled, read):
    """Per symbol: read flag, correctness, class and byte-model regressors (Eqs. D1 / C2)."""
    row = {int(e): k for k, e in enumerate(read["entry"])}
    sel = enrolled["selection"]
    n = len(sel)
    is_read, correct, cls = np.zeros(n, bool), np.zeros(n, bool), np.full(n, 2)
    regress, bit_agree = [None] * n, [None] * n
    for p, s in enumerate(sel):
        k = row.get(s["entry"])
        if k is None:
            continue
        is_read[p] = True
        cls[p] = int(read["cls"][k])
        a = np.array([q[0] for q in s["pairs"]])
        b = np.array([q[1] for q in s["pairs"]])
        c = np.array([q[2] for q in s["pairs"]])
        y = read["desc"][k][a] - read["desc"][k][b]
        tau = np.zeros(len(c)) if variant.bits == "conventional" else fold.tau[c]
        if variant.bits == "pit":
            y, tau = normal_scores(y, c, fold.quantiles), np.zeros(len(c))
        bits = (y > tau).astype(int)
        correct[p] = pack(bits) == s["byte"]
        bit_agree[p] = bits == s["bits"]
        e = s["entry"]
        if variant.retention == "affinity":
            w = (read["upper"][k][a] - read["lower"][k][a]) + (read["upper"][k][b] - read["lower"][k][b])
            z = np.log(np.abs(y - tau) / (w + 1e-3) + CODE.confidence_floor)
            regress[p] = [z.mean(), z.min(), read["affinity"][k], read["quality"][k],
                          reference.observations[e] / 3.0, enrolled["pi"][e]]
        else:
            conf = np.log(np.abs(y - tau) / np.sqrt(fold.sigma0[family(a, b)]) + CODE.confidence_floor)
            regress[p] = [conf.mean(), conf.min(), *read["regress"][k], enrolled["pi"][e], len(obs[e]) / 3.0,
                          s["meta"]]
    return is_read, correct, cls, regress, bit_agree


def decide(variant: Variant, fold: Fold, reference, obs, enrolled, read):
    is_read, correct, cls, regress, bit_agree = symbol_reads(variant, fold, reference, obs, enrolled, read)
    n = len(is_read)
    eps = np.full(n, np.nan)
    if is_read.any() and fold.byte_model is not None:
        eps[is_read] = fold.byte_model.predict(np.array([r for r in regress if r is not None]))
    erased = ~is_read
    if variant.retention != "none":
        erased = erased | (np.nan_to_num(eps, nan=1.0) > CODE.retain_threshold)
    retained = ~erased
    confidence = np.array([regress[p][0] if regress[p] is not None else np.nan for p in range(n)])
    return {"released": fast_release(correct, erased, eps, n, schedule=variant.schedule),
            "released_k": [fast_release(correct, erased, eps, n, k=kk, schedule=variant.schedule) if n > kk else False
                           for kk in FRONTIER_K],
            "confidence": confidence[is_read], "correct_read": correct[is_read], "n": n,
            "read": int(is_read.sum()),
            "read_correct": int((correct & is_read).sum()), "retained": int(retained.sum()),
            "retained_correct": int((correct & retained).sum()),
            "S": int((correct & retained).sum() - (~correct & retained).sum()),
            "by_class": [[int(np.sum((cls == c) & is_read)), int(np.sum((cls == c) & is_read & correct))]
                         for c in range(3)],
            "uncovered": int(np.sum(~is_read)), "bit_agree": bit_agree, "cls": cls}


# ============================================================================ fold fitting
def _training_records(dbs, variant):
    """(dataset, finger, reference, cache record) of every enrollable training record."""
    out = []
    for d in dbs:
        refs = references(d, variant.reading.matcher)
        cache = load_cache(d, variant.reading)
        for f in FINGERS:
            reference, _ = refs[f]
            if reference is not None and cache[f].get("failure") is None:
                out.append((d, f, reference, cache[f]))
    return out


def _genuine_reads(cache_record, finger):
    for imp in PROBES:
        attempt = cache_record["reads"][f"{finger}_{imp}"]
        if attempt["gate"]:
            yield attempt["poses"][0]


def fit_fold(variant: Variant, test: str, *, population_cache: dict | None = None) -> Fold:
    train = training_databases(test)
    descriptors = np.vstack([population_descriptors(d, variant.reading) for d in train])
    tau = population_median_table(descriptors)
    quantiles = None
    if variant.bits == "pit":
        values = descriptors[:, PAIR_A] - descriptors[:, PAIR_B]
        quantiles = np.quantile(values, PIT_PROBABILITIES, axis=0).T.copy()
    records = _training_records(train, variant)
    # sigma_0 per family from genuine probe-minus-enrollment differences
    diffs, ms, fams = [], [], []
    fam_all = family(PAIR_A[VALID_PAIRS], PAIR_B[VALID_PAIRS])
    for d, f, reference, cache in records:
        obs = cache["obs"]
        for read in _genuine_reads(cache, f):
            for k, e in enumerate(read["entry"]):
                if not len(obs[e]):
                    continue
                ys = obs[e][:, PAIR_A[VALID_PAIRS]] - obs[e][:, PAIR_B[VALID_PAIRS]]
                y = read["desc"][k][PAIR_A[VALID_PAIRS]] - read["desc"][k][PAIR_B[VALID_PAIRS]]
                if quantiles is not None:
                    ys = normal_scores(ys, VALID_PAIRS, quantiles)
                    y = normal_scores(y, VALID_PAIRS, quantiles)
                diffs.append(y - np.mean(ys, axis=0))
                ms.append(np.full(len(VALID_PAIRS), len(obs[e])))
                fams.append(fam_all)
    sigma0 = sigma0_from_differences(np.concatenate(diffs), np.concatenate(ms), np.concatenate(fams))
    # survival: entry read in a gate-passing genuine training attempt
    xs, ys = [], []
    for d, f, reference, cache in records:
        for read in _genuine_reads(cache, f):
            label = np.zeros(reference.count)
            label[read["entry"]] = 1.0
            xs.append(reference.features)
            ys.append(label)
    survival = fit_logistic(np.vstack(xs), np.concatenate(ys))
    fold = Fold(test, train, tau, sigma0, survival, quantiles=quantiles)
    if variant.transfer:
        from sctc.coding.selection import Population
        fold.population, fold.theta = theta_for(train, variant)
    app = DOMAINS.calibration_app
    # symbol-error calibration (C4): every candidate symbol of every training entry
    if variant.bits in ("pflip", "pit"):
        x, y = [], []
        for d, f, reference, cache in records:
            material = record_material(d, f, "calibration")
            enrolled = enroll(variant, fold, reference, cache["obs"], material, app, all_candidates=True)
            for read in _genuine_reads(cache, f):
                is_read, correct, *_ = symbol_reads(Variant("tmp", variant.reading, variant.bits, False, "none"),
                                                    fold, reference, cache["obs"], enrolled, read)
                for p, s in enumerate(enrolled["selection"]):
                    if is_read[p]:
                        x.append([s["meta"]])
                        y.append(float(not correct[p]))
        fold.symbol_error = fit_logistic(np.array(x), np.array(y))
    # byte-error model and symbol law
    feats, wrong = [], []
    for d, f, reference, cache in records:
        material = record_material(d, f, "calibration")
        enrolled = enroll(variant, fold, reference, cache["obs"], material, app, envelope=cache.get("envelope"))
        if enrolled is None:
            continue
        for read in _genuine_reads(cache, f):
            is_read, correct, cls, regress, _ = symbol_reads(variant, fold, reference, cache["obs"], enrolled, read)
            for p in np.flatnonzero(is_read):
                feats.append(regress[p])
                wrong.append(float(not correct[p]))
    if variant.retention != "none" or True:
        fold.byte_model = fit_logistic(np.array(feats), np.array(wrong))
        retained = fold.byte_model.predict(np.array(feats)) <= CODE.retain_threshold \
            if variant.retention != "none" else np.ones(len(wrong), bool)
        fold.law = (float(1 - retained.mean()), float(np.array(wrong)[retained].mean()) if retained.any() else 0.5)
    return fold


def theta_for(train, variant):
    """Population (mu, Sigma, Q) and the tilt theta matched to impostor correspondences of the training fold."""
    from engine import matches
    from common import load_template, match_from_dict
    from sctc.coding.selection import Population
    from sctc.config import DESCRIPTOR
    q = np.ones(DESCRIPTOR.geometry_dim)          # matcher distance on the 48-D RCH block (Eq. M1)
    population = Population.fit(np.vstack([population_descriptors(d, variant.reading) for d in train]), q)
    selected, centred = [], []
    for d in train:
        refs, ms = references(d), matches(d)
        for f in FINGERS:
            reference, _ = refs[f]
            if reference is None:
                continue
            fdesc = reference.template.descriptor
            centred.append(fdesc - population.mu)
            for pf in FINGERS:
                if pf == f:
                    continue
                for imp in PROBES:
                    m = match_from_dict(ms[str(f)][f"{pf}_{imp}"])
                    probe = load_template(d, f"{pf}_{imp}")
                    for i, j in m.correspondences:
                        diff = fdesc[i] - probe.descriptor[j]
                        selected.append(float(np.sum(q * diff * diff)))
    theta = population.solve_theta(float(np.mean(selected)), np.vstack(centred))
    return population, theta


# ============================================================================ evaluation of one test database
def evaluate(variant: Variant, test: str, fold: Fold | None = None, *, collect_bits: bool = False,
             collect_confidence: bool = False):
    fold = fit_fold(variant, test) if fold is None else fold
    refs = references(test, variant.reading.matcher)
    cache = load_cache(test, variant.reading)
    rows, records, bits, confidence = [], [], [], []
    for f in FINGERS:
        reference, failure = refs[f]
        enrolled = None
        if reference is not None:
            enrolled = enroll(variant, fold, reference, cache[f]["obs"], record_material(test, f, "evaluation"), APP_ID,
                              envelope=cache[f].get("envelope"))
            if enrolled is None:
                failure = "symbol_allocation_failed"
        records.append({"finger": f, "enrolled": enrolled is not None, "failure": failure,
                        "n": enrolled["n"] if enrolled else None,
                        "predicted": enrolled["predicted"] if enrolled else None})
        for pf in FINGERS:
            for imp in PROBES:
                stem = f"{pf}_{imp}"
                row = {"db": test, "finger": f, "probe": stem, "genuine": pf == f, "enrolled": enrolled is not None}
                if enrolled is None:
                    row.update({"gate": False, "released": False, "code_only": False})
                    rows.append(row)
                    continue
                attempt = cache[f]["reads"][stem]
                outcomes = [decide(variant, fold, reference, cache[f]["obs"], enrolled, read)
                            for read in attempt["poses"]]
                first = outcomes[0]
                row.update({"gate": attempt["gate"], "score": attempt["score"],
                            "released": bool(attempt["gate"] and first["released"]),
                            "code_only": bool(first["released"]),
                            "any_pose": [bool(any(o["released"] for o in outcomes[:h + 1])) for h in range(len(outcomes))],
                            "released_k": [bool(attempt["gate"] and x) for x in first["released_k"]],
                            "code_only_k": [bool(x) for x in first["released_k"]],
                            **{k: first[k] for k in ("n", "read", "read_correct", "retained", "retained_correct", "S",
                                                     "by_class", "uncovered")}})
                rows.append(row)
                if collect_confidence:
                    confidence.append((pf == f, first["confidence"], first["correct_read"]))
                if collect_bits:
                    for p, s in enumerate(enrolled["selection"]):
                        if first["bit_agree"][p] is not None and first["cls"][p] == 0:
                            bits.append((f, p, pf == f, first["bit_agree"][p]))
        if collect_bits and enrolled is not None:
            records[-1]["selection"] = enrolled["selection"]
    return {"rows": rows, "records": records, "bits": bits, "fold": fold, "confidence": confidence}
