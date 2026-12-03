"""Evaluation metrics with explicit definitions.

Verification (FVC conventions, Maio et al. 2002):
    FMR(t)  = #{impostor scores >= t} / N_I
    FNMR(t) = (#{genuine scores < t} + REJ_NGRA) / N_G
    t1 = max{t in S : FNMR(t) <= FMR(t)},  t2 = min{t in S : FNMR(t) >= FMR(t)}
    [EER_low, EER_high] = [FNMR(t1), FMR(t1)] if FNMR(t1)+FMR(t1) <= FMR(t2)+FNMR(t2)
                          [FMR(t2), FNMR(t2)] otherwise
    EER = (EER_low + EER_high) / 2,  S = observed genuine and impostor scores.

A tail operating point FMR <= x is reported only when N_I >= 3 / x (rule of
three); otherwise it is "not estimable".

Unlinkability (Gomez-Barrero et al. 2018), with omega = 1:
    D(s) = max(0, 2 LR(s) / (1 + LR(s)) - 1),  D_sys = sum_s p(s | mated) D(s).
"""
from __future__ import annotations

import numpy as np
from scipy import stats as _stats

BOOTSTRAP_DRAWS = 2000


def _rates(genuine, impostor, thresholds, gw=None, iw=None, rejected_genuine=0.0):
    g = np.asarray(genuine, float)
    i = np.asarray(impostor, float)
    gw = np.ones(len(g)) if gw is None else np.asarray(gw, float)
    iw = np.ones(len(i)) if iw is None else np.asarray(iw, float)
    t = np.asarray(thresholds, float)
    order_g = np.argsort(g)
    cg = np.concatenate([[0.0], np.cumsum(gw[order_g])])
    below = cg[np.searchsorted(g[order_g], t, side="left")]          # genuine < t
    order_i = np.argsort(i)
    ci = np.concatenate([[0.0], np.cumsum(iw[order_i])])
    at_or_above = ci[-1] - ci[np.searchsorted(i[order_i], t, side="left")]  # impostor >= t
    n_g = gw.sum() + rejected_genuine
    fnmr = (below + rejected_genuine) / n_g if n_g > 0 else np.full(len(t), np.nan)
    fmr = at_or_above / iw.sum() if iw.sum() > 0 else np.full(len(t), np.nan)
    return fmr, fnmr


def fvc_eer(genuine, impostor, *, gw=None, iw=None, rejected_genuine=0.0) -> dict:
    g = np.asarray(genuine, float)
    i = np.asarray(impostor, float)
    support = np.unique(np.concatenate([g, i, [0.0, 1.0 + 1e-12]]))
    fmr, fnmr = _rates(g, i, support, gw, iw, rejected_genuine)
    low_side = np.flatnonzero(fnmr <= fmr)
    high_side = np.flatnonzero(fnmr >= fmr)
    t1 = low_side.max() if len(low_side) else 0
    t2 = high_side.min() if len(high_side) else len(support) - 1
    if fnmr[t1] + fmr[t1] <= fmr[t2] + fnmr[t2]:
        low, high = fnmr[t1], fmr[t1]
    else:
        low, high = fmr[t2], fnmr[t2]
    return {"eer": float((low + high) / 2), "eer_low": float(low), "eer_high": float(high),
            "t1": float(support[t1]), "t2": float(support[t2])}


def operating_points(genuine, impostor, *, rejected_genuine=0.0) -> dict:
    g = np.asarray(genuine, float)
    i = np.asarray(impostor, float)
    support = np.unique(np.concatenate([g, i, [0.0, 1.0 + 1e-12]]))
    fmr, fnmr = _rates(g, i, support, rejected_genuine=rejected_genuine)
    result = {}
    for label, x in (("FMR100", 1e-2), ("FMR1000", 1e-3), ("FMR10000", 1e-4)):
        if len(i) < 3.0 / x:
            result[label] = None
        else:
            result[label] = float(np.min(fnmr[fmr <= x]))
    result["ZeroFMR"] = float(np.min(fnmr[fmr <= 0.0]))
    result["ZeroFNMR"] = float(np.min(fmr[fnmr <= 0.0])) if np.any(fnmr <= 0.0) else 1.0
    return result


def det_curve(genuine, impostor, *, rejected_genuine=0.0):
    g = np.asarray(genuine, float)
    i = np.asarray(impostor, float)
    support = np.unique(np.concatenate([g, i, [0.0, 1.0 + 1e-12]]))
    fmr, fnmr = _rates(g, i, support, rejected_genuine=rejected_genuine)
    return support, fmr, fnmr


def clopper_pearson(successes: int, trials: int, level: float = 0.95) -> tuple[float, float]:
    if trials == 0:
        return (float("nan"), float("nan"))
    alpha = 1 - level
    low = 0.0 if successes == 0 else _stats.beta.ppf(alpha / 2, successes, trials - successes + 1)
    high = 1.0 if successes == trials else _stats.beta.ppf(1 - alpha / 2, successes + 1, trials - successes)
    return float(low), float(high)


def zero_event_upper(trials: int, level: float = 0.95) -> float:
    """One-sided exact upper bound 1 - (1 - level)^(1/N) for zero observed events."""
    return float(1 - (1 - level) ** (1.0 / trials)) if trials else float("nan")


def cluster_bootstrap_eer(genuine, genuine_finger, impostor, impostor_fingers, *, seed: int,
                          draws: int = BOOTSTRAP_DRAWS, level: float = 0.95) -> tuple[float, float]:
    """Finger-cluster bootstrap: genuine pairs weighted by their finger's multiplicity,
    impostor pairs by the product of both endpoint multiplicities."""
    rng = np.random.default_rng(seed)
    fingers = np.unique(np.concatenate([genuine_finger, np.ravel(impostor_fingers)]))
    index = {f: n for n, f in enumerate(fingers)}
    gf = np.array([index[f] for f in genuine_finger])
    i0 = np.array([index[f] for f in np.asarray(impostor_fingers)[:, 0]])
    i1 = np.array([index[f] for f in np.asarray(impostor_fingers)[:, 1]])
    values = []
    for _ in range(draws):
        counts = np.bincount(rng.integers(0, len(fingers), len(fingers)), minlength=len(fingers)).astype(float)
        gw, iw = counts[gf], counts[i0] * counts[i1]
        if gw.sum() == 0 or iw.sum() == 0:
            continue
        values.append(fvc_eer(genuine, impostor, gw=gw, iw=iw)["eer"])
    alpha = (1 - level) / 2
    return float(np.quantile(values, alpha)), float(np.quantile(values, 1 - alpha))


def cluster_bootstrap_rate(success: np.ndarray, cluster: np.ndarray, *, seed: int, draws: int = BOOTSTRAP_DRAWS,
                           level: float = 0.95) -> tuple[float, float]:
    success = np.asarray(success, float)
    clusters, inverse = np.unique(cluster, return_inverse=True)
    sums = np.bincount(inverse, weights=success, minlength=len(clusters))
    sizes = np.bincount(inverse, minlength=len(clusters)).astype(float)
    rng = np.random.default_rng(seed)
    draws_idx = rng.integers(0, len(clusters), (draws, len(clusters)))
    rates = sums[draws_idx].sum(1) / sizes[draws_idx].sum(1)
    alpha = (1 - level) / 2
    return float(np.quantile(rates, alpha)), float(np.quantile(rates, 1 - alpha))


def paired_cluster_bootstrap_difference(a: np.ndarray, b: np.ndarray, cluster: np.ndarray, *, seed: int,
                                        draws: int = BOOTSTRAP_DRAWS, level: float = 0.95) -> dict:
    """Bootstrap of mean(a) - mean(b) over clusters (both arms resampled jointly)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    clusters, inverse = np.unique(cluster, return_inverse=True)
    da = np.bincount(inverse, weights=a, minlength=len(clusters))
    db = np.bincount(inverse, weights=b, minlength=len(clusters))
    sizes = np.bincount(inverse, minlength=len(clusters)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(clusters), (draws, len(clusters)))
    diff = (da[idx].sum(1) - db[idx].sum(1)) / sizes[idx].sum(1)
    alpha = (1 - level) / 2
    return {"difference": float(a.mean() - b.mean()), "low": float(np.quantile(diff, alpha)),
            "high": float(np.quantile(diff, 1 - alpha)), "p_le_zero": float(np.mean(diff <= 0))}


def exact_sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial test of discordant pairs (McNemar)."""
    n = wins + losses
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * _stats.binom.cdf(min(wins, losses), n, 0.5)))


def unlinkability(mated, non_mated, bins=None) -> dict:
    """D_sys of Gomez-Barrero et al. (omega = 1) from discrete or binned linkage scores."""
    mated = np.asarray(mated, float)
    non_mated = np.asarray(non_mated, float)
    if bins is None:
        edges = np.unique(np.concatenate([mated, non_mated]))
        edges = np.concatenate([edges - 0.5e-9, [edges[-1] + 0.5e-9]])
    else:
        edges = np.asarray(bins, float)
    pm, _ = np.histogram(mated, edges)
    pn, _ = np.histogram(non_mated, edges)
    pm = pm / max(pm.sum(), 1)
    pn = pn / max(pn.sum(), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.where(pn > 0, pm / pn, np.inf)
        local = np.where(lr > 1, 2 * lr / (1 + lr) - 1, 0.0)
    local = np.where(np.isinf(lr) & (pm > 0), 1.0, local)
    return {"D_sys": float(np.sum(pm * local)), "edges": edges.tolist(), "p_mated": pm.tolist(),
            "p_non_mated": pn.tolist(), "D_local": np.nan_to_num(local).tolist()}
