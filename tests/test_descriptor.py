"""Descriptor mathematics: exact RCH evaluation, structural zeros, rigid invariance."""
import itertools

import numpy as np
import pytest

from sctc.coding.bits import STRUCTURAL_ZERO
from sctc.config import DESCRIPTOR
from sctc.descriptor.rch import atoms, channels, displacement_sigma, minutia_moments, rank_feature_expectation
from sctc.types import wrap_angle


def _brute_force_moment(points, angles, quality, anchor, radius, k):
    """Enumerate every joint displacement state of anchor and neighbours (Theorem 1)."""
    states = atoms(radius)
    p, a, q = np.asarray(points, float), np.asarray(angles, float), np.asarray(quality, float)
    others = [j for j in range(len(p)) if j != anchor]
    c, s = np.cos(a[anchor]), np.sin(a[anchor])
    rotation = np.array([[c, -s], [s, c]])
    total = np.zeros(24, complex)
    probability = 1.0 / len(states) ** (len(others) + 1)
    for anchor_state in range(len(states)):
        for joint in itertools.product(range(len(states)), repeat=len(others)):
            # displacements act in the anchor frame: Z = u + D_j - A with u the local offset
            local = np.array([(p[j] - p[anchor]) @ rotation + states[t] - states[anchor_state]
                              for j, t in zip(others, joint)])
            distance = np.linalg.norm(local, axis=1)
            order = sorted(range(len(others)), key=lambda x: (distance[x], others[x]))
            included = [x for x in order if distance[x] <= DESCRIPTOR.neighborhood_radius][:k]
            for x in included:
                z = local[x]
                beta = wrap_angle(a[others[x]] - a[anchor])
                total += probability * channels(np.array(distance[x]), np.arctan2(z[1], z[0]), beta,
                                                np.sqrt(q[anchor] * q[others[x]]))
    return total


@pytest.mark.parametrize("seed", range(3))
def test_rch_equals_enumeration(seed):
    rng = np.random.default_rng(seed)
    points = rng.uniform(0, 60, (5, 2))
    angles = rng.uniform(0, 2 * np.pi, 5)
    quality = rng.uniform(0.3, 1.0, 5)
    states = atoms(np.sqrt(10.0))
    probability = np.full(len(states), 1.0 / len(states))
    anchor, k = 0, 2
    idx = np.arange(1, 5)
    c, s = np.cos(angles[anchor]), np.sin(angles[anchor])
    rotation = np.array([[c, -s], [s, c]])
    displacement = states[None, None, :, :] - states[:, None, None, :]
    delta = points[idx] - points[anchor]
    z = (delta @ rotation)[None, :, None, :] + displacement
    distance = np.linalg.norm(delta[None, :, None, :] + displacement @ rotation.T, axis=-1)
    beta = wrap_angle(angles[idx] - angles[anchor])[None, :, None]
    weight = np.sqrt(quality[anchor] * quality[idx])[None, :, None]
    exact = rank_feature_expectation(distance, channels(distance, np.arctan2(z[..., 1], z[..., 0]), beta, weight),
                                     probability, np.tile(probability, (len(idx), 1)), k,
                                     DESCRIPTOR.neighborhood_radius)["joint"]
    np.testing.assert_allclose(exact, _brute_force_moment(points, angles, quality, anchor, np.sqrt(10.0), k),
                               atol=1e-12)


def test_structural_zero_components_are_identically_zero():
    rng = np.random.default_rng(0)
    for _ in range(4):
        n = int(rng.integers(10, 40))
        rows = minutia_moments(rng.uniform(0, 250, (n, 2)), rng.uniform(0, 2 * np.pi, n), rng.uniform(0.2, 1, n))
        assert np.all(rows[:, list(STRUCTURAL_ZERO)] == 0.0)
        assert np.any(rows[:, [c for c in range(48) if c not in STRUCTURAL_ZERO]] != 0.0)


def test_rigid_invariance_of_minutia_moments():
    rng = np.random.default_rng(1)
    points = rng.uniform(0, 200, (25, 2))
    angles = rng.uniform(0, 2 * np.pi, 25)
    quality = rng.uniform(0.2, 1, 25)
    psi = 0.7
    rotation = np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi), np.cos(psi)]])
    moved = points @ rotation.T + np.array([31.0, -12.5])
    a = minutia_moments(points, angles, quality)
    b = minutia_moments(moved, np.mod(angles + psi, 2 * np.pi), quality)
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_displacement_sigma():
    assert displacement_sigma(np.sqrt(10.0)) == pytest.approx(2.0)
    assert np.allclose(atoms(0.0), 0.0)


# ----------------------------------------------------------------------------- anchors (Eqs. A1-A3)
from sctc.descriptor.anchors import anchor_moments, convex_hull, coverage, inside_hull  # noqa: E402


def test_anchor_operator_at_a_minutia_with_r0_zero_equals_minutia_descriptor():
    rng = np.random.default_rng(7)
    p, a, q = rng.uniform(0, 300, (30, 2)), rng.uniform(0, 2 * np.pi, 30), rng.uniform(0.2, 1, 30)
    np.testing.assert_allclose(anchor_moments(p, a, p, a, q, r0=0.0), minutia_moments(p, a, q), atol=1e-12)


def test_anchor_operator_is_rigidly_invariant_off_minutiae():
    rng = np.random.default_rng(8)
    p, a, q = rng.uniform(0, 200, (25, 2)), rng.uniform(0, 2 * np.pi, 25), rng.uniform(0.2, 1, 25)
    anchors, theta = rng.uniform(40, 160, (6, 2)), rng.uniform(0, 2 * np.pi, 6)
    psi, shift = -1.1, np.array([12.0, 40.0])
    rot = np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi), np.cos(psi)]])
    left = anchor_moments(anchors, theta, p, a, q, r0=12.0)
    right = anchor_moments(anchors @ rot.T + shift, theta + psi, p @ rot.T + shift, a + psi, q, r0=12.0)
    np.testing.assert_allclose(left, right, atol=1e-9)


def test_presence_law_equals_enumeration_of_presence_patterns():
    """Theorem T1': the presence-marginalised moment is the expectation over all presence patterns."""
    rng = np.random.default_rng(9)
    p, a, q = rng.uniform(0, 70, (6, 2)), rng.uniform(0, 2 * np.pi, 6), rng.uniform(0.3, 1, 6)
    presence = rng.uniform(0.2, 0.95, 6)
    anchor, theta = np.array([[35.0, 35.0]]), np.array([0.4])
    from sctc.descriptor import anchors as module
    original = module.normalise_rows
    module.normalise_rows = lambda x: x          # compare unnormalised moments
    try:
        marginal = anchor_moments(anchor, theta, p, a, q, r0=8.0, presence=presence)
        expected = np.zeros_like(marginal)
        for pattern in itertools.product((0, 1), repeat=6):
            keep = np.array(pattern, bool)
            weight = np.prod(np.where(keep, presence, 1 - presence))
            if keep.any():
                expected += weight * anchor_moments(anchor, theta, p[keep], a[keep], q[keep], r0=8.0)
    finally:
        module.normalise_rows = original
    np.testing.assert_allclose(marginal, expected, atol=1e-12)


def test_coverage_requires_hull_and_neighbours():
    square = np.array([[0, 0], [100, 0], [100, 100], [0, 100], [50, 50]], float)
    hull = convex_hull(square)
    assert len(hull) == 4
    assert inside_hull(np.array([[50, 50], [150, 50]]), hull).tolist() == [True, False]
    assert coverage(np.array([[50, 50], [10, 10]]), square, n_min=5, radius=80.0).tolist() == [True, False]
