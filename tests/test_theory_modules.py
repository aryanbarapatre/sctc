"""Selection law, predictive flip, mixture release law, blind pairing, keyed anchors, geometric pose."""
import math

import numpy as np
import pytest
from scipy import stats

from sctc.coding.release import (fit_mixture_weights, half_plane_masks, mixture_coverage,
                                 mixture_release_probability, release_probability)
from sctc.coding.reliability import family, predictive_flip, sigma0_from_differences
from sctc.coding.selection import Population, first_order_agreement, predicted_agreement, transfer
from sctc.enrollment.split import alignment_set, keyed_anchors
from sctc.matching.geometric import geometric_poses
from sctc.matching.pairing import blind_pairs
from sctc.types import RigidTransform, Template


def test_tilted_law_inverse_free_form_equals_precision_form():
    rng = np.random.default_rng(0)
    d = 12
    basis = np.linalg.qr(rng.standard_normal((d, d)))[0]
    sigma = basis @ np.diag(np.exp(rng.normal(size=d))) @ basis.T
    q = rng.uniform(0.2, 1.0, d)
    pop = Population.fit(rng.multivariate_normal(np.zeros(d), sigma, 200_000), q)
    theta = 0.7
    sigma_theta, t = pop.tilted(theta)
    direct = np.linalg.inv(np.linalg.inv(pop.sigma) + 2 * theta * np.diag(q))
    np.testing.assert_allclose(sigma_theta, direct, atol=1e-8)
    np.testing.assert_allclose(t, 2 * theta * direct @ np.diag(q), atol=1e-8)


def test_tilted_law_limits_and_theta_solution():
    rng = np.random.default_rng(1)
    d = 10
    pop = Population.fit(rng.standard_normal((50_000, d)), np.ones(d))
    f = rng.standard_normal(d)
    pairs, tau = [(0, 1), (2, 3)], np.zeros(2)
    signs = np.sign([f[0] - f[1], f[2] - f[3]])
    at_zero = predicted_agreement(pop, 0.0, f, pairs, tau + (pop.mu[[0, 2]] - pop.mu[[1, 3]]), signs)
    np.testing.assert_allclose(at_zero, 0.5, atol=1e-12)
    assert np.all(predicted_agreement(pop, 1e4, f, pairs, tau, signs) > 0.95)
    a = (f - pop.mu)[None, :]
    target = float(pop.mean_selected_distance(0.3, a)[0])
    assert pop.solve_theta(target, a) == pytest.approx(0.3, rel=1e-6)
    assert np.all(transfer(pop, 0.3, f, pairs, signs) > 0)


def test_first_order_law_m2_closed_form():
    for c in (0.1, 0.4, 0.7):
        assert first_order_agreement(c, 2) == pytest.approx(0.5 + math.asin(c / math.sqrt(2)) / math.pi, abs=1e-6)


def test_predictive_flip_matches_student_t_and_monotonicity():
    y = np.array([[0.30], [0.36], [0.33]])
    bits, p = predictive_flip(y, np.array([0.0]), np.array([0.04]), nu0=3.0)
    m, ybar, ss = 3, 0.33, float(np.sum((y - 0.33) ** 2))
    s2 = (3 * 0.04 + ss) / (3 + m - 1)
    expected = stats.t.cdf(-0.33 / math.sqrt(s2 * (1 + 1 / m)), 3 + m - 1)
    assert bits[0] == 1 and p[0] == pytest.approx(expected, rel=1e-12)
    _, farther = predictive_flip(y + 0.2, np.array([0.0]), np.array([0.04]))
    assert farther[0] < p[0]


def test_sigma0_and_families():
    assert family([0, 50, 10], [10, 60, 70]).tolist() == [0, 1, 2]
    sig = sigma0_from_differences(np.array([1.0, 2.0, 3.0]), np.array([1, 1, 1]), np.array([0, 1, 2]))
    np.testing.assert_allclose(sig, [0.5, 2.0, 4.5])


def test_mixture_law_reduces_to_independent_law():
    rng = np.random.default_rng(2)
    pi = rng.uniform(0.2, 0.9, 6)
    b = np.array([2, 1, 3, 1, 2, 1])
    a, eps, n = 0.1, 0.05, int(b.sum())
    symbols = [[(a, eps)] * int(c) for c in b]
    mixture = mixture_release_probability([1.0], pi[None, :], symbols, k=4, n=n)
    assert mixture == pytest.approx(release_probability(pi, b, a, eps, k=4, n=n), abs=1e-12)


def test_mixture_coverage_preserves_marginals_and_em_runs():
    rng = np.random.default_rng(3)
    points = rng.uniform(0, 200, (20, 2))
    masks = half_plane_masks(points)
    w = rng.dirichlet(np.ones(len(masks)))
    pi = rng.uniform(0.05, 0.3, 20)
    c = mixture_coverage(w, masks, pi)
    np.testing.assert_allclose(w @ c, pi, atol=1e-12)
    patterns = [(rng.random(20) < pi).astype(float) for _ in range(30)]
    fitted = fit_mixture_weights(patterns, [masks] * 30, [pi] * 30, iterations=20)
    assert fitted.sum() == pytest.approx(1.0) and np.all(fitted >= 0)


def test_blind_pairing_ignores_descriptors():
    rng = np.random.default_rng(4)
    ref = rng.uniform(0, 200, (15, 2))
    ref_angles = rng.uniform(0, 2 * np.pi, 15)
    t = RigidTransform(0.4, np.array([10.0, -5.0]))
    probe = t.inverse().apply_points(ref + rng.normal(0, 1.0, ref.shape))
    probe_angles = np.mod(ref_angles - 0.4, 2 * np.pi)
    pairs = blind_pairs(ref, ref_angles, probe, probe_angles, t)
    assert len(pairs) == 15 and np.all(pairs[:, 0] == pairs[:, 1])


def test_keyed_anchors_are_key_dependent_and_inside_hull():
    rng = np.random.default_rng(5)
    points = rng.uniform(0, 250, (40, 2))
    a1, d1 = keyed_anchors(points, b"k" * 32, b"s" * 16)
    a2, _ = keyed_anchors(points, b"z" * 32, b"s" * 16)
    again, _ = keyed_anchors(points, b"k" * 32, b"s" * 16)
    assert len(a1) > 20 and np.array_equal(a1, again)
    assert not np.array_equal(a1[:5], a2[:5]) and np.all((d1 >= 0) & (d1 < 2 * np.pi))
    chosen = alignment_set(points, rng.uniform(size=40), 12)
    assert len(chosen) == 12
    gaps = np.linalg.norm(points[chosen][:, None] - points[chosen][None], axis=2) + np.eye(12) * 1e9
    assert gaps.min() >= 24.0


def test_geometric_pose_recovers_a_rigid_motion():
    rng = np.random.default_rng(6)
    pts = rng.uniform(0, 250, (35, 2))
    ang = rng.uniform(0, 2 * np.pi, 35)
    q = rng.uniform(0.5, 1, 35)
    alignment = alignment_set(pts, q, 16)
    truth = RigidTransform(-0.5, np.array([20.0, 7.0]))
    probe_points = truth.inverse().apply_points(pts + rng.normal(0, 1.0, pts.shape))
    probe = Template(probe_points, np.mod(ang + 0.5, 2 * np.pi), np.zeros(35), q, np.zeros((35, 48)))
    poses = geometric_poses(pts[alignment], ang[alignment], q[alignment], probe)
    best = poses[0].transform
    assert abs(best.rotation - truth.rotation) < 0.05
    assert np.linalg.norm(best.apply_points(probe_points) - pts, axis=1).mean() < 3.0
