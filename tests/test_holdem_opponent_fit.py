from dataclasses import replace

import numpy as np
import pytest

from poker_lab.bots.archetypes import Archetype, mean_params
from poker_lab.engine.basic_agents import CallingAgent
from poker_lab.engine.simulator import SeatedPlayer, TableSimulator
from poker_lab.exploit.lbr.equity import blocked_mask, cards_to_ids, combo_index
from poker_lab.exploit.lbr.opponent_fit import OpponentFit, size_mass
from poker_lab.schema import HandStatus, TableConfig
from poker_lab.schema.cards import FULL_DECK


@pytest.fixture
def fit_and_hand():
    fit = OpponentFit([mean_params(Archetype.TAG), mean_params(Archetype.LAG)])
    simulator = TableSimulator(
        TableConfig("test", 2, 1, 2),
        [SeatedPlayer(0, "hero", CallingAgent()), SeatedPlayer(1, "villain", CallingAgent())],
        seed=98,
    )
    return fit, simulator.play_hand()


def test_clipped_raise_sizes_form_a_distribution():
    for center in (4, 20, 200):
        assert sum(size_mass(bet, center, 4, 200) for bet in range(4, 201)) == pytest.approx(1)
    assert size_mass(5, 5, 5, 5) == 1


def test_completed_likelihood_marginalizes_one_combo_and_conditions_on_shown_cards(fit_and_hand):
    fit, hand = fit_and_hand
    own, opponent = (hand.hole_cards_of(i) for i in (0, 1))
    known = (*hand.board_cards(), *(c.card for c in own.cards))
    legal = ~blocked_mask(cards_to_ids(known))
    known_combo = combo_index(*cards_to_ids(c.card for c in opponent.cards))
    evidence = list(fit._evidence(hand, 0))
    by_combo = np.prod([e.taken for e in evidence], axis=0)
    shown = replace(hand, hole_cards=(own, replace(opponent, shown=True)))
    hidden = replace(hand, hole_cards=(own, replace(opponent, shown=False)))
    redacted = replace(hand, hole_cards=(own, replace(opponent, cards=None, shown=False)))
    np.testing.assert_allclose(np.exp(fit.log_likelihood(shown, 0)), by_combo[:, known_combo])
    expected = by_combo[:, legal].mean(axis=1)
    np.testing.assert_allclose(np.exp(fit.log_likelihood(hidden, 0)), expected)
    np.testing.assert_allclose(np.exp(fit.log_likelihood(redacted, 0)), expected)


def test_heldout_predictions_ignore_future_cards_and_showdown(fit_and_hand):
    fit, hand = fit_and_hand
    prior = fit.posteriors([], 0, (0,))
    used = {*hand.board_cards(), *(c.card for hc in hand.hole_cards for c in hc.cards)}
    new_card = next(c for c in FULL_DECK if c not in used)
    changed = replace(hand, board=(*hand.board[:-1], replace(hand.board[-1], card=new_card)))
    hidden = replace(hand, hole_cards=(hand.hole_cards_of(0),))
    probs = np.stack([p for _, p in fit.predict(hand, 0, prior)])
    other_board = np.stack([p for _, p in fit.predict(changed, 0, prior)])
    other_cards = np.stack([p for _, p in fit.predict(hidden, 0, prior)])
    np.testing.assert_array_equal(probs[:-1], other_board[:-1])
    np.testing.assert_array_equal(probs, other_cards)
    np.testing.assert_allclose(probs.sum(axis=-1), 1)


def test_fitter_rejects_in_progress_records(fit_and_hand):
    fit, hand = fit_and_hand
    live = replace(hand, status=HandStatus.IN_PROGRESS, hole_cards=(), showdown=(), payouts=())
    with pytest.raises(ValueError, match="completed hands"):
        fit.posteriors([live], 0, (1,))
