"""Numerical verification of every theoretical result of the paper (synthetic, seeded; no fingerprint data).

Each check prints one line and is stored in results/theory_checks.json.

  T1    RCH moment = enumeration of all joint displacement states (Theorem 1)
  T1p   presence-marginalised moment = enumeration of all presence patterns (Theorem T1')
  P2p   deletion jump <= q_j (w_j Phi_j + max w_l Phi_l) (Proposition 2')
  M1    rotating the anchor frame by Delta multiplies channel (c,m,n) by exp(-i(m+n)Delta); Gaussian factor
  R2    release law = enumeration (Theorem 2); mixture law (Eq. R4) = simulation
  C4    predictive flip probability = simulation of the conjugate normal model
  S1    concomitant principle: selection acts only through the selected distance
  S2    universal ceiling 1 - (1 - alpha0)^M
  S3    first-order Gaussian law and its M = 2 closed form
  S4    tilted law against nearest-of-M Monte Carlo
  S6    zero-transfer direction is selection-blind
  S7    truncation (retention by distance) raises agreement as predicted
  M2    blind reading: agreement = collision probability <= 2^-Hmin
  M4    Chernoff bound >= exact binomial tail
  M8    blind retention leaves expected impostor contribution unchanged
"""
from __future__ import annotations

import itertools
import json
import math

import numpy as np
from scipy import stats

import common  # noqa: F401
from common import RESULTS, write_json
from sctc.coding.release import (half_plane_masks, mixture_coverage, mixture_release_probability,
                                 release_probability)
from sctc.coding.reliability import predictive_flip
from sctc.coding.selection import Population, first_order_agreement, selection_ceiling
from sctc.config import DESCRIPTOR
from sctc.descriptor import anchors as anchor_module
from sctc.descriptor.anchors import anchor_moments
from sctc.descriptor.rch import atoms, channels
from sctc.types import wrap_angle

SEED = 20261113
rng = np.random.default_rng(SEED)
Phi = stats.norm.cdf
RESULTS_OUT = {}


def record(name, value, ok):
    RESULTS_OUT[name] = {"value": value, "pass": bool(ok)}
    print(f"{name:5s} {'PASS' if ok else 'FAIL'}  {json.dumps(value, default=float)[:220]}", flush=True)


def _raw(fn, *args, **kwargs):
    original = anchor_module.normalise_rows
    anchor_module.normalise_rows = lambda x: x
    try:
        return fn(*args, **kwargs)
    finally:
        anchor_module.normalise_rows = original


# ----------------------------------------------------------------------------- descriptor
def check_t1():
    worst = 0.0
    for trial in range(3):
        p = rng.uniform(0, 60, (5, 2))
        a = rng.uniform(0, 2 * np.pi, 5)
        q = rng.uniform(0.3, 1, 5)
        anchor, theta = np.array([[30.0, 30.0]]), np.array([rng.uniform(0, 2 * np.pi)])
        exact = _raw(anchor_moments, anchor, theta, p, a, q, r0=0.0, atom_radius=math.sqrt(10.0))[0]
        states = atoms(math.sqrt(10.0))
        c, s = np.cos(theta[0]), np.sin(theta[0])
        rot = np.array([[c, -s], [s, c]])
        total = np.zeros(24, complex)
        weight = 1.0 / len(states) ** 6
        for joint in itertools.product(range(len(states)), repeat=6):
            local = np.array([(p[j] - anchor[0]) @ rot + states[joint[j + 1]] - states[joint[0]] for j in range(5)])
            d = np.linalg.norm(local, axis=1)
            for j in sorted(range(5), key=lambda x: (d[x], x))[:DESCRIPTOR.neighborhood_k]:
                if d[j] <= DESCRIPTOR.neighborhood_radius:
                    total += weight * channels(np.array(d[j]), np.arctan2(local[j, 1], local[j, 0]),
                                               wrap_angle(a[j] - theta[0]), np.sqrt(q[j]))
        worst = max(worst, float(np.max(np.abs(np.stack([total.real, total.imag], -1).ravel() - exact))))
    record("T1", {"max_abs_error": worst}, worst < 1e-10)   # 15,625 summed states


def check_t1p():
    p = rng.uniform(0, 70, (6, 2))
    a = rng.uniform(0, 2 * np.pi, 6)
    q = rng.uniform(0.3, 1, 6)
    presence = rng.uniform(0.2, 0.95, 6)
    anchor, theta = np.array([[35.0, 35.0]]), np.array([0.4])
    marginal = _raw(anchor_moments, anchor, theta, p, a, q, r0=8.0, presence=presence)
    expected = np.zeros_like(marginal)
    for pattern in itertools.product((0, 1), repeat=6):
        keep = np.array(pattern, bool)
        if keep.any():
            expected += np.prod(np.where(keep, presence, 1 - presence)) * _raw(anchor_moments, anchor, theta, p[keep],
                                                                                a[keep], q[keep], r0=8.0)
    error = float(np.max(np.abs(marginal - expected)))
    record("T1p", {"max_abs_error": error}, error < 1e-12)


def check_p2p():
    """Deletion of neighbour j changes the unnormalised moment by at most q_j (w_j Phi_j + max w_l Phi_l)."""
    worst_ratio = 0.0
    for _ in range(200):
        n = int(rng.integers(6, 25))
        p = rng.uniform(0, 160, (n, 2))
        a = rng.uniform(0, 2 * np.pi, n)
        q = rng.uniform(0.2, 1, n)
        presence = rng.uniform(0.3, 1.0, n)
        anchor, theta = np.array([[80.0, 80.0]]), np.array([0.0])
        j = int(rng.integers(n))
        full = _raw(anchor_moments, anchor, theta, p, a, q, r0=8.0, atom_radius=0.0, presence=presence)[0]
        keep = np.arange(n) != j
        less = _raw(anchor_moments, anchor, theta, p[keep], a[keep], q[keep], r0=8.0, atom_radius=0.0,
                    presence=presence[keep])[0]
        jump = float(np.linalg.norm(full - less))
        bound_phi = math.sqrt(len(DESCRIPTOR.radial_centers) * 6)       # |phi| <= sqrt(#channels) for unit radial factors
        bound = presence[j] * (np.sqrt(q[j]) + np.sqrt(q).max()) * bound_phi
        worst_ratio = max(worst_ratio, jump / bound)
    record("P2p", {"max_jump_over_bound": worst_ratio}, worst_ratio <= 1.0 + 1e-9)


def check_m1():
    """With displacements fixed in the image frame, rotating the frame by Delta multiplies channel (m, n) by
    exp(-i (m + n) Delta); averaging over Gaussian Delta gives exp(-(m+n)^2 sigma^2 / 2)."""
    p = rng.uniform(0, 150, (20, 2))
    a = rng.uniform(0, 2 * np.pi, 20)
    q = rng.uniform(0.3, 1, 20)
    anchor = np.array([[75.0, 75.0]])
    delta = 0.3
    base = _raw(anchor_moments, anchor, np.array([0.0]), p, a, q, r0=8.0, atom_radius=0.0)[0]
    turned = _raw(anchor_moments, anchor, np.array([delta]), p, a, q, r0=8.0, atom_radius=0.0)[0]
    z0 = base[0::2] + 1j * base[1::2]
    z1 = turned[0::2] + 1j * turned[1::2]
    order = np.array([m + n for _ in DESCRIPTOR.radial_centers for m in DESCRIPTOR.angular_harmonics
                      for n in DESCRIPTOR.orientation_harmonics])
    error = float(np.max(np.abs(z1 - z0 * np.exp(-1j * order * delta))))
    sigma = math.radians(4.0)
    factors = {int(t): float(math.exp(-t * t * sigma * sigma / 2)) for t in range(4)}
    record("M1", {"max_abs_error": error, "gaussian_factors_sigma_4deg": factors}, error < 1e-12)


# ----------------------------------------------------------------------------- release law and reliability
def check_r2():
    from itertools import product
    pi = rng.uniform(0, 1, 4)
    b = np.array([2, 1, 2, 1])
    a, eps = 0.2, 0.15
    n = int(b.sum())
    worst = 0.0
    for k in range(-2, n + 1):
        brute = 0.0
        for alive in product((0, 1), repeat=4):
            w_alive = np.prod([x if s else 1 - x for x, s in zip(pi, alive)])
            symbols = [s for s, c in zip(alive, b) for _ in range(c)]
            for outcome in product((-1, 0, 1), repeat=n):
                w, value = w_alive, 0
                for survived, y in zip(symbols, outcome):
                    if not survived:
                        if y:
                            w = 0.0
                            break
                        continue
                    w *= {1: (1 - a) * (1 - eps), 0: a, -1: (1 - a) * eps}[y]
                    value += y
                if w and value >= k:
                    brute += w
        worst = max(worst, abs(brute - release_probability(pi, b, a, eps, k=k, n=n)))
    # mixture law against simulation
    points = rng.uniform(0, 200, (12, 2))
    masks = half_plane_masks(points, 4, (0.5,))
    w = rng.dirichlet(np.ones(len(masks)))
    pi_e = rng.uniform(0.3, 0.9, 12)
    c = mixture_coverage(w, masks, pi_e)
    symbols = [[(rng.uniform(0, 0.3), rng.uniform(0, 0.3)) for _ in range(int(rng.integers(1, 5)))] for _ in range(12)]
    n2 = sum(len(s) for s in symbols)
    exact = mixture_release_probability(w, c, symbols, k=6, n=n2)
    trials, hits = 200_000, 0
    scen = rng.choice(len(w), size=trials, p=w)
    covered = rng.random((trials, 12)) < c[scen]
    total = np.zeros(trials)
    for e, syms in enumerate(symbols):
        for a_p, e_p in syms:
            u = rng.random(trials)
            y = np.where(u < a_p, 0, np.where(rng.random(trials) < e_p, -1, 1))
            total += covered[:, e] * y
    simulated = float(np.mean(total >= 6))
    se = math.sqrt(simulated * (1 - simulated) / trials)
    record("R2", {"enumeration_max_error": worst, "mixture_exact": exact, "mixture_simulated": simulated},
           worst < 1e-12 and abs(exact - simulated) < 4 * se + 1e-4)


def check_c4():
    worst = 0.0
    for m in (1, 2, 3):
        sigma0_sq, nu0, tau = 0.04, 3.0, 0.0
        trials = 400_000
        # draw sigma^2 from the prior, mu flat approximated by a wide uniform, then condition on ybar
        sigma2 = nu0 * sigma0_sq / rng.chisquare(nu0, trials)
        mu = rng.uniform(-1.5, 1.5, trials)
        y = mu[:, None] + np.sqrt(sigma2)[:, None] * rng.standard_normal((trials, m))
        probe = mu + np.sqrt(sigma2) * rng.standard_normal(trials)
        ybar = y.mean(axis=1)
        window = np.abs(ybar - 0.2) < 0.01
        if m > 1:
            spread = np.sum((y - ybar[:, None]) ** 2, axis=1)
            window &= np.abs(spread - 0.02) < 0.004
        flips = float(np.mean((probe[window] > tau) != (ybar[window] > tau)))
        yy = np.array([[0.2]]) if m == 1 else (0.2 + np.array([[-0.1], [0.1]]) if m == 2 else
                                               0.2 + np.array([[-0.1], [0.0], [0.1]]))
        if m == 3:
            yy = 0.2 + np.array([[-0.1], [0.0], [0.1]]) * math.sqrt(0.02 / 0.02)
        _, predicted = predictive_flip(yy, np.array([tau]), np.array([sigma0_sq]), nu0)
        se = math.sqrt(max(flips * (1 - flips), 1e-6) / max(window.sum(), 1))
        worst = max(worst, abs(flips - float(predicted[0])) / max(se, 1e-9))
    record("C4", {"max_z_score": worst}, worst < 4.0)


# ----------------------------------------------------------------------------- selection theory
def _gaussian_case(d, anisotropic):
    if anisotropic:
        values = np.exp(rng.normal(0, 0.8, d))
        basis = np.linalg.qr(rng.standard_normal((d, d)))[0]
        sigma = basis @ np.diag(values) @ basis.T
        q = np.where(np.arange(d) < int(0.6 * d), 0.75, 0.25)
    else:
        sigma, q = np.eye(d), np.ones(d)
    return sigma, q, np.linalg.cholesky(sigma)


def _select(a, q, chol, m, trials):
    d = len(a)
    x = rng.standard_normal((trials, m, d)) @ chol.T
    distance = ((x - a) ** 2) @ q
    index = distance.argmin(axis=1)
    return x[np.arange(trials), index], distance[np.arange(trials), index], x, distance


def check_selection():
    out = {}
    # S2 ceiling and S1 concomitant principle
    sigma, q, chol = _gaussian_case(20, True)
    a = chol @ rng.standard_normal(20)
    w = rng.standard_normal(20)
    sign = np.sign(w @ a)
    selected, dsel, x, distance = _select(a, q, chol, 10, 60_000)
    agree_sel = np.mean(sign * (selected @ w) > 0)
    alpha0 = np.mean(sign * (x[:, 0] @ w) > 0)
    out["S2"] = {"agreement": float(agree_sel), "ceiling": selection_ceiling(float(alpha0), 10)}
    ok_s2 = agree_sel <= out["S2"]["ceiling"]
    # S1: agreement of selected candidates in a distance bin equals that of unselected candidates in the same bin
    bins = np.quantile(dsel, np.linspace(0.2, 0.8, 7))
    flat_d, flat_x = distance.ravel(), x.reshape(-1, 20)
    gaps = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s_mask = (dsel >= lo) & (dsel < hi)
        u_mask = (flat_d >= lo) & (flat_d < hi)
        gaps.append(abs(np.mean(sign * (selected[s_mask] @ w) > 0) - np.mean(sign * (flat_x[u_mask] @ w) > 0)))
    out["S1"] = {"max_bin_gap": float(max(gaps))}
    ok_s1 = max(gaps) < 0.03
    # S3: M = 2 closed form vs quadrature; S4 tilted law vs Monte Carlo
    s3 = max(abs(first_order_agreement(c, 2) - (0.5 + math.asin(c / math.sqrt(2)) / math.pi)) for c in (0.1, 0.3, 0.6))
    out["S3"] = {"m2_closed_form_error": s3}
    s4 = []
    for d, aniso in ((44, True), (80, True)):
        sigma, q, chol = _gaussian_case(d, aniso)
        a = chol @ rng.standard_normal(d)
        pop = Population(np.zeros(d), sigma, q, *_half(sigma, q))
        w = rng.standard_normal(d)
        for m in (5, 20):
            sel, dsel, _, _ = _select(a, q, chol, m, 20_000)
            theta = pop.solve_theta(float(dsel.mean()), a[None, :])
            st, t = pop.tilted(theta)
            s = np.sign(w @ a)
            predicted = Phi(s * (w @ t @ a) / math.sqrt(w @ st @ w))
            s4.append(abs(predicted - np.mean(s * (sel @ w) > 0)))
    out["S4"] = {"max_abs_error": float(max(s4))}
    # S6: a zero-transfer direction stays near one half
    sigma, q, chol = _gaussian_case(44, True)
    a = chol @ rng.standard_normal(44)
    pop = Population(np.zeros(44), sigma, q, *_half(sigma, q))
    sel, dsel, _, _ = _select(a, q, chol, 20, 30_000)
    theta = pop.solve_theta(float(dsel.mean()), a[None, :])
    _, t = pop.tilted(theta)
    r = t @ a
    w0 = a - (a @ r) / (r @ r) * r
    agree0 = float(np.mean(np.sign(w0 @ a) * (sel @ w0) > 0))
    out["S6"] = {"zero_transfer_agreement": agree0}
    # S7: retention by distance raises agreement (truncation keeps the 20% closest)
    s7_keep = dsel <= np.quantile(dsel, 0.2)
    wa = a / np.linalg.norm(a)
    out["S7"] = {"all": float(np.mean(sel @ wa > 0)), "retained": float(np.mean(sel[s7_keep] @ wa > 0))}
    ok = ok_s1 and ok_s2 and s3 < 1e-5 and max(s4) < 0.03 and abs(agree0 - 0.5) < 0.05 \
        and out["S7"]["retained"] > out["S7"]["all"]
    record("SEL", out, ok)


def _half(sigma, q):
    values, vectors = np.linalg.eigh(sigma)
    half = (vectors * np.sqrt(np.clip(values, 0, None))) @ vectors.T
    lam, u = np.linalg.eigh(half @ (q[:, None] * half))
    return half, np.clip(lam, 0, None), u


def check_m2_m4_m8():
    # M2: independent enrolled/probe symbols agree with probability sum_v P(v)^2 <= max_v P(v)
    probs = rng.dirichlet(np.full(256, 0.3))
    z = rng.choice(256, 400_000, p=probs)
    zh = rng.choice(256, 400_000, p=probs)
    collision = float(np.sum(probs ** 2))
    measured = float(np.mean(z == zh))
    ok2 = abs(measured - collision) < 5 * math.sqrt(collision / 400_000) and collision <= probs.max()
    # M4: Chernoff bound >= exact binomial tail of S >= k
    n_c, k, alpha = 120, 16, 0.3
    need = math.ceil((n_c + k) / 2)
    exact = float(stats.binom.sf(need - 1, n_c, alpha))
    x = (n_c + k) / (2 * n_c)
    kl = x * math.log(x / alpha) + (1 - x) * math.log((1 - x) / (1 - alpha))
    chernoff = math.exp(-n_c * kl)
    # M8: retention independent of correctness leaves E[Y | retained] = 2 alpha - 1
    correct = rng.random(500_000) < alpha
    retained = rng.random(500_000) < 0.6
    y = np.where(correct, 1, -1)
    ok8 = abs(y[retained].mean() - (2 * alpha - 1)) < 0.01
    record("M248", {"collision": collision, "measured": measured, "binomial_tail": exact, "chernoff": chernoff,
                    "retained_mean_Y": float(y[retained].mean()), "expected": 2 * alpha - 1},
           ok2 and chernoff >= exact and ok8)


if __name__ == "__main__":
    for check in (check_t1, check_t1p, check_p2p, check_m1, check_r2, check_c4, check_selection, check_m2_m4_m8):
        check()
    write_json(RESULTS / "theory_checks.json", {"seed": SEED, "checks": RESULTS_OUT})
    print("all pass" if all(v["pass"] for v in RESULTS_OUT.values()) else "SOME CHECKS FAILED")
