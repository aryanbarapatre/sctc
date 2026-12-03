"""Bits, release law, Reed--Solomon code offset and GMD decoding."""
from itertools import product
import secrets

import numpy as np
import pytest

from sctc.coding.bits import (DIMENSION, PAIRS, STRUCTURAL_ZERO, candidate_number, enrollment_bit, entry_bits, pack,
                              population_median_table, stability_margin, unpack)
from sctc.coding.decoding import decode_gmd
from sctc.coding.release import release_distribution, release_probability
from sctc.coding.rs import commit, decode
from sctc.keys import candidate_order


def brute_force_release(pi, b, a, eps, k):
    """Enumerate every survival pattern and every symbol outcome."""
    total, n = 0.0, int(sum(b))
    for alive in product((0, 1), repeat=len(pi)):
        weight_alive = np.prod([p if s else 1 - p for p, s in zip(pi, alive)])
        symbols = [s for s, count in zip(alive, b) for _ in range(count)]
        for outcome in product((-1, 0, 1), repeat=n):
            w, value = weight_alive, 0
            for survived, y in zip(symbols, outcome):
                if not survived:
                    if y != 0:
                        w = 0.0
                        break
                    continue
                w *= {1: (1 - a) * (1 - eps), 0: a, -1: (1 - a) * eps}[y]
                value += y
            if w and value >= k:
                total += w
    return total


@pytest.mark.parametrize("seed", range(4))
def test_release_law_matches_enumeration(seed):
    rng = np.random.default_rng(seed)
    pi = rng.uniform(0, 1, 4)
    b = np.array([2, 1, 2, 1])
    a, eps = rng.uniform(0, 0.4), rng.uniform(0, 0.3)
    n = int(b.sum())
    for k in range(-2, n + 1):
        assert release_probability(pi, b, a, eps, k=k, n=n) == pytest.approx(brute_force_release(pi, b, a, eps, k),
                                                                            abs=1e-12)
    assert release_distribution(pi, b, a, eps, n).sum() == pytest.approx(1.0, abs=1e-12)


def test_candidate_numbers_are_lexicographic():
    assert all(candidate_number(a, b) == i for i, (a, b) in enumerate(PAIRS))


def test_keyed_order_is_a_permutation_and_key_dependent():
    key, salt = secrets.token_bytes(32), secrets.token_bytes(16)
    order = candidate_order(key, salt, "label", DIMENSION)
    assert sorted(c for _, _, c in order) == list(range(len(PAIRS)))
    assert order != candidate_order(secrets.token_bytes(32), salt, "label", DIMENSION)


def test_margin_is_zero_exactly_when_unstable():
    rng = np.random.default_rng(2)
    for _ in range(500):
        lower = rng.normal(size=DIMENSION)
        upper = lower + rng.exponential(0.2, size=DIMENSION)
        a, b = sorted(rng.choice(DIMENSION, 2, replace=False))
        tau = float(rng.normal(scale=0.3))
        assert (stability_margin(lower, upper, a, b, tau) > 0) == (enrollment_bit(lower, upper, a, b, tau) is not None)


def test_entry_bits_are_ranked_keyed_and_exclude_constants():
    rng = np.random.default_rng(3)
    lower = rng.normal(size=DIMENSION)
    upper = lower + rng.exponential(0.05, size=DIMENSION)
    tau = rng.normal(scale=0.1, size=len(PAIRS))
    key, salt = secrets.token_bytes(32), secrets.token_bytes(16)
    bits = entry_bits(lower, upper, tau, key, salt, "entry-1")
    assert 0 < len(bits) <= 32
    assert all(b.a not in STRUCTURAL_ZERO and b.b not in STRUCTURAL_ZERO for b in bits)
    margins = [b.margin for b in bits]
    assert margins == sorted(margins, reverse=True)
    other = entry_bits(lower, upper, tau, secrets.token_bytes(32), salt, "entry-1")
    assert len({(b.a, b.b) for b in bits} & {(b.a, b.b) for b in other}) < len(bits)


def test_population_median_balances_bits():
    rng = np.random.default_rng(4)
    x = rng.normal(loc=np.linspace(-1, 1, DIMENSION), size=(4001, DIMENSION))
    tau = population_median_table(x)
    diff = x[:, [a for a, _ in PAIRS]] - x[:, [b for _, b in PAIRS]]
    assert np.all(np.abs(np.mean(diff > tau, axis=0) - 0.5) < 1e-3)


def test_pack_round_trip():
    assert pack([1, 0, 0, 0, 0, 0, 0, 1]) == 0x81
    assert all(pack(unpack(v)) == v for v in range(256))


@pytest.mark.parametrize("n", [48, 97, 160, 255])
def test_rs_unique_decoding_boundary(n):
    """2e + s = n - k decodes; one more error does not."""
    rng = np.random.default_rng(n)
    z = bytes(rng.integers(0, 256, n, dtype=np.uint8))
    key = secrets.token_bytes(32)
    commitment, secret = commit(z, k=16, verifier_key=key)
    probe = bytearray(z)
    s = (n - 16) // 3
    s += (n - 16 - s) % 2                       # make n - k - s even so the boundary is exact
    errors = list(range(s, s + (n - 16 - s) // 2))
    for p in errors:
        probe[p] ^= 0xA5
    assert 2 * len(errors) + s == n - 16
    assert decode(bytes(probe), commitment, list(range(s)), verifier_key=key).secret == secret
    probe[errors[-1] + 1] ^= 0x3C
    assert not decode(bytes(probe), commitment, list(range(s)), verifier_key=key).accepted


def test_gmd_recovers_errors_hidden_among_unreliable_symbols():
    rng = np.random.default_rng(5)
    z = bytes(rng.integers(0, 256, 48, dtype=np.uint8))
    key = secrets.token_bytes(32)
    commitment, secret = commit(z, k=16, verifier_key=key)
    probe = bytearray(z)
    erased = list(range(26))
    wrong = [30, 31, 32, 33]                    # 2*4 + 26 = 34 > 32 at the first attempt
    for p in wrong:
        probe[p] ^= 0x5A
    eps = np.full(48, 0.05)
    eps[wrong] = 0.4
    single, _, _ = decode_gmd(bytes(probe), erased, eps, commitment, key, schedule=(0,))
    assert not single.accepted
    result, attempts, extra = decode_gmd(bytes(probe), erased, eps, commitment, key, schedule=(0, 4, 8))
    assert result.accepted and result.secret == secret and extra == 4 and attempts == 2


def test_gmd_never_exceeds_the_decoding_budget():
    key = secrets.token_bytes(32)
    commitment, _ = commit(bytes(range(48)), k=16, verifier_key=key)
    result, attempts, _ = decode_gmd(bytes(48), list(range(30)), np.full(48, 0.3), commitment, key,
                                     schedule=(0, 2, 4))
    assert not result.accepted and attempts == 2
