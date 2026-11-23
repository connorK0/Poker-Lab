"""The next-action pilot sees the same public prefix it would have seen at the table."""

from dataclasses import replace

import numpy as np

from experiments.holdem_action_learning import (
    N_SITUATION,
    PREFIX_LENGTH,
    Pool,
    action_examples,
    examples,
    extract,
    shuffle_prefix,
)
from poker_lab.engine import SeatedPlayer, TableSimulator
from poker_lab.engine.basic_agents import CallingAgent
from poker_lab.profiling.stats import C, hand_counters
from poker_lab.schema import FULL_DECK, CardObservation, TableConfig, redact_hole_cards


def _hand():
    players = [SeatedPlayer(i, str(i), CallingAgent()) for i in range(2)]
    return TableSimulator(TableConfig("causal", 2, 1, 2), players, seed=98).play_hand()


def test_action_prefix_and_board_exclude_future_information():
    hand = _hand()
    taken = list(action_examples(hand))
    assert len(taken) > PREFIX_LENGTH
    assert not taken[0][2].any()
    for i, (_, _, prefix, _) in enumerate(taken):
        assert prefix[:, 0].sum() == min(i, PREFIX_LENGTH)
    assert np.array_equal(taken[1][2][0, 2:5], np.eye(3)[taken[0][3]])
    public = list(action_examples(redact_hole_cards(hand)))
    assert all(
        np.array_equal(t[2], p[2]) and t[1] == p[1] for t, p in zip(taken, public, strict=True)
    )
    reserved = set(hand.board_cards()) | {o.card for hc in hand.hole_cards for o in hc.cards}
    spare = next(c for c in FULL_DECK if c not in reserved)
    changed = list(action_examples(replace(hand, board=(*hand.board[:3], CardObservation(spare)))))
    for original, edited in zip(taken, changed, strict=True):
        _, context, prefix, _ = original
        if context[0] <= 1:  # preflop and flop cannot see the new turn
            assert context == edited[1]
            np.testing.assert_array_equal(prefix, edited[2])
    original, shuffled = taken[-1][2], shuffle_prefix(taken[-1][2][None], 98)[0]
    assert sorted(map(tuple, original)) == sorted(map(tuple, shuffled))


def test_frozen_profile_ignores_the_scored_hand_and_every_later_hand():
    hand = _hand()
    players = ["0", "1"]
    rows = np.asarray(extract(hand, {"0": 0, "1": 1}, 2), dtype=np.float32)
    totals = [np.tile(c, (3, 1)) for _, c in hand_counters(hand)]
    pool = Pool(rows, totals, players, np.zeros(2, dtype=int), 3)
    cold = examples(pool, (0, 1, 2), seed=98, n=0)
    warm = examples(pool, (0, 1, 2), seed=98, n=2)
    assert np.any(warm.context[:, N_SITUATION:] != cold.context[:, N_SITUATION:])
    totals[0][2, C["hands"]] += 999
    np.testing.assert_array_equal(examples(pool, (0, 1, 2), seed=98, n=2).context, warm.context)
