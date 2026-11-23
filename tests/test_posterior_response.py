import numpy as np

from experiments.holdem_fit_followup import PRIOR_BLEND, posterior_variants
from poker_lab.exploit.lbr.posterior_response import choose_deviation, systematic_members


def test_posterior_variants_preserve_sparse_support_and_anchor_regularized_fit():
    rows = posterior_variants(np.array([0.0, -1000.0, 0.0, -1000.0]), 2)
    np.testing.assert_allclose(rows.sum(axis=1), 1)
    np.testing.assert_array_equal(rows[[0, 2], 2:], 0)
    np.testing.assert_allclose(rows[2, 1], PRIOR_BLEND / 2)
    np.testing.assert_allclose(rows[3, [1, 3]], PRIOR_BLEND / 4)


def test_systematic_members_coalesces_repeated_draws_and_skips_zero_weight():
    members, weights = systematic_members(np.array([0.01, 0.24, 0.0, 0.75]), 4)
    np.testing.assert_array_equal(members, [1, 3])
    np.testing.assert_array_equal(weights, [0.25, 0.75])


def test_guard_falls_back_when_the_best_mean_has_a_negative_lower_tail():
    weights = np.array([0.1, 0.9])
    gains = np.array([[-1.0, 0.4], [3.0, 0.3]])
    assert choose_deviation(weights, gains, guard=False) == 0
    assert choose_deviation(weights, gains, guard=True) is None
    gains[0, 0] = 0.01
    assert choose_deviation(weights, gains, guard=True) == 0
    assert choose_deviation(weights, -gains, guard=False) is None
