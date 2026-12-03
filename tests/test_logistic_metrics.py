"""Ridge logistic estimator and evaluation metrics."""
import numpy as np
import pytest
from scipy.optimize import minimize

from sctc.metrics import (clopper_pearson, exact_sign_test, fvc_eer, operating_points,
                               paired_cluster_bootstrap_difference, unlinkability, zero_event_upper)
from sctc.logistic import auc, fit_logistic, sigmoid


def test_irls_matches_direct_optimisation():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3))
    y = (rng.uniform(size=400) < sigmoid(0.3 + x @ np.array([1.0, -2.0, 0.5]))).astype(float)
    model = fit_logistic(x, y, ridge=1.0)
    z = (x - np.array(model.mean)) / np.array(model.scale)
    design = np.column_stack([np.ones(len(y)), z])

    def objective(w):
        p = np.clip(sigmoid(design @ w), 1e-15, 1 - 1e-15)
        return -(y @ np.log(p) + (1 - y) @ np.log(1 - p)) + 0.5 * np.sum(w[1:] ** 2)

    direct = minimize(objective, np.zeros(4), method="BFGS", options={"gtol": 1e-10}).x
    assert model.converged
    np.testing.assert_allclose(model.weights, direct, atol=1e-5)


def test_auc_matches_pairwise_definition():
    rng = np.random.default_rng(1)
    p = np.round(rng.uniform(size=200), 2)
    y = rng.uniform(size=200) < p
    pos, neg = p[y], p[~y]
    pairwise = np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])
    assert auc(y, p) == pytest.approx(pairwise, abs=1e-12)


def test_fvc_eer_separable_and_crossing():
    assert fvc_eer([0.9, 0.8, 0.7], [0.1, 0.2, 0.3])["eer"] == 0.0
    result = fvc_eer([0.2, 0.6, 0.8, 0.9], [0.1, 0.3, 0.5, 0.7])
    assert 0.0 < result["eer"] < 0.5
    assert result["eer_low"] <= result["eer"] <= result["eer_high"]


def test_operating_points_estimability():
    genuine = np.linspace(0.3, 1.0, 280)
    impostor = np.linspace(0.0, 0.4, 2880)
    points = operating_points(genuine, impostor)
    assert points["FMR100"] is not None
    assert points["FMR1000"] is None            # 2,880 < 3/0.001
    assert points["FMR10000"] is None
    assert operating_points(genuine, impostor[:45])["FMR100"] is None


def test_clopper_pearson_and_zero_event_bound():
    low, high = clopper_pearson(0, 450)
    assert low == 0.0 and high == pytest.approx(1 - 0.025 ** (1 / 450), rel=1e-9)
    assert zero_event_upper(450) == pytest.approx(0.006635, abs=1e-6)
    low, high = clopper_pearson(5, 10)
    assert low == pytest.approx(0.187086, abs=1e-5) and high == pytest.approx(0.812914, abs=1e-5)


def test_unlinkability_extremes():
    assert unlinkability([1, 2, 3, 4], [1, 2, 3, 4])["D_sys"] == pytest.approx(0.0)
    assert unlinkability([5, 6, 7], [1, 2, 3])["D_sys"] == pytest.approx(1.0)
    middle = unlinkability([1, 2, 2, 3], [1, 1, 2, 3])["D_sys"]
    assert 0.0 < middle < 1.0


def test_paired_bootstrap_and_sign_test():
    a = np.array([1, 1, 1, 0] * 25, float)
    b = np.array([1, 0, 0, 0] * 25, float)
    cluster = np.repeat(np.arange(20), 5)
    result = paired_cluster_bootstrap_difference(a, b, cluster, seed=1)
    assert result["difference"] == pytest.approx(0.5)
    assert result["low"] > 0
    assert exact_sign_test(10, 0) == pytest.approx(2 * 0.5 ** 10)
