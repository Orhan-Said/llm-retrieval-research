"""The tests behind the embed_gap verdicts: the two-level bootstrap over builds and
queries, the build-level permutation test, the matched pairs and the verdict."""

import numpy as np
import pytest

from lrr.next.embed_gap import inference


def test_two_level_bootstrap_on_a_constant_difference():
    got = inference.two_level(np.ones((2, 2)), np.full((2, 2), 0.5), paired_builds=True)
    assert (got["diff"], got["low"], got["high"]) == (0.5, 0.5, 0.5)
    assert got["p"] == pytest.approx(0.0002, abs=1e-6)
    assert (got["build_diff_min"], got["build_diff_max"]) == (0.5, 0.5)


def test_two_level_bootstrap_sees_build_noise_when_builds_differ():
    a = np.array([[1.0, 1.0], [0.0, 0.0]])
    b = np.array([[0.5, 0.5], [0.5, 0.5]])
    same = inference.two_level(a, b, paired_builds=True)
    apart = inference.two_level(a, b, paired_builds=False)
    assert same["diff"] == apart["diff"] == 0.0
    assert (same["build_diff_min"], same["build_diff_max"]) == (-0.5, 0.5)
    assert apart["low"] == -0.5 and apart["high"] == 0.5
    with pytest.raises(ValueError, match="queries"):
        inference.two_level(np.ones((2, 3)), np.ones((2, 2)), paired_builds=True)


def test_build_permutation():
    high = [0.70, 0.71, 0.72, 0.73, 0.74]
    low = [0.60, 0.61, 0.62, 0.63, 0.64]
    assert inference.build_permutation(high, low) == pytest.approx(0.007937, abs=1e-6)
    assert inference.build_permutation([0.5] * 5, [0.5] * 5) == 1.0


def test_matched_pairs_take_the_nearest_unused_partner_within_tolerance():
    got = inference.matched_pairs(np.array([1.00, 1.005, 1.20]), np.array([1.01, 1.019, 1.5]),
                                  tol=0.02)
    assert got == [(0, 0), (1, 1)]
    # A is taken in ascending order; a tie goes to the lower row of B.
    assert inference.matched_pairs(np.array([1.1, 1.0]), np.array([1.05, 1.05]),
                                   tol=0.1) == [(1, 0), (0, 1)]


def test_verdicts():
    assert inference.verdict(0.01, 0.03) == {"direction": "higher", "within_margin": True}
    assert inference.verdict(-0.02, 0.08) == {"direction": "none", "within_margin": False}
    assert inference.verdict(-0.04, -0.01) == {"direction": "lower", "within_margin": True}


def test_gap_diff_of_two_corpora():
    vault_held, vault_q = np.full((2, 3), 0.9), np.full((2, 3), 0.6)
    other_held, other_q = np.full((2, 4), 0.8), np.full((2, 4), 0.7)
    got = inference.gap_diff(vault_held, vault_q, other_held, other_q)
    assert got["diff"] == pytest.approx(0.2)
    assert got["low"] == pytest.approx(0.2) and got["high"] == pytest.approx(0.2)


def test_gap_on_one_corpus():
    got = inference.gap(np.full((2, 3), 0.9), np.full((2, 4), 0.6))
    assert got["gap"] == pytest.approx(0.3)
    assert (got["gap_low"], got["gap_high"]) == (pytest.approx(0.3), pytest.approx(0.3))
