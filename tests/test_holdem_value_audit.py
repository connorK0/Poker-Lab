import random

import numpy as np
import pytest
from phevaluator import evaluate_7cards

from experiments.holdem_value_audit import (
    FLOP_SAMPLE,
    HERO,
    REFERENCE,
    TABLE,
    VILLAIN,
    Capture,
    Replay,
    exact_range,
    opponent,
    rollout,
    sampled_deck,
    table,
)
from poker_lab.bots import Archetype, mean_params
from poker_lab.engine.agent import Decision
from poker_lab.exploit.lbr.equity import EquityCache, blocked_mask, cards_to_ids, combo_index
from poker_lab.exploit.lbr.models import ParametricBotModel
from poker_lab.schema import FULL_DECK, Street, seat_order_from_button


@pytest.fixture(scope="module", params=[200, 17, 383], ids=["even", "hero-short", "opponent-short"])
def river_spot(request):
    model = ParametricBotModel(mean_params(Archetype.TAG))
    hero = Capture(98)
    hero.street = Street.RIVER
    starting_stacks = {HERO: request.param, VILLAIN: 400 - request.param}
    simulator = table(hero, opponent(model), 99, starting_stacks=starting_stacks)
    for hand in simulator.play(100):
        if hero.spot is not None:
            return hero.spot, hand, model
    pytest.fail("no river spot in fixed development sample")


def test_conditional_range_excludes_blockers_and_contains_recorded_combo(river_spot):
    spot, hand, model = river_spot
    weights = exact_range(spot, model, EquityCache(flop_sample=FLOP_SAMPLE))
    blocked = blocked_mask(cards_to_ids((*spot.hole_cards, *spot.public.board)))
    assert weights.sum() == pytest.approx(1)
    assert np.all(weights[blocked] == 0)
    actual = [c.card for c in hand.hole_cards_of(VILLAIN).cards]
    assert weights[combo_index(*cards_to_ids(actual))] > 0


def test_river_checkdown_replays_known_board_and_matches_direct_payoff(river_spot):
    spot, _, model = river_spot
    w = exact_range(spot, model, EquityCache(flop_sample=FLOP_SAMPLE))
    combo = int(np.argmax(w))
    deck = sampled_deck(spot, combo, random.Random(98))
    assert set(deck) == set(FULL_DECK)
    order = seat_order_from_button((HERO, VILLAIN), spot.public.button_seat)
    hero_start = 2 * order.index(HERO)
    villain_start = 2 * order.index(VILLAIN)
    assert deck[hero_start : hero_start + 2] == spot.hole_cards
    assert deck[4:9] == spot.public.board
    hero_rank = evaluate_7cards(*spot.hole_cards, *spot.public.board)
    villain_rank = evaluate_7cards(*deck[villain_start : villain_start + 2], *spot.public.board)
    share = 1 if hero_rank < villain_rank else 0.5 if hero_rank == villain_rank else 0
    call = spot.legal.call_amount
    sunk = sum(a.amount for a in spot.public.actions if a.seat == HERO)
    expected = (share * (spot.public.pot + call) - sunk - call) / TABLE.big_blind
    assert rollout(spot, REFERENCE, deck, 98, model, checkdown=True) == pytest.approx(expected)


def test_replay_stops_betting_after_the_requested_street(river_spot):
    spot, _, _ = river_spot
    raise_to = Decision.bet_raise(spot.legal.min_raise_to)

    class Raise:
        def act(self, _view, _rng):
            return raise_to

    assert Replay((), Raise(), play_through=Street.TURN).act(spot, None) == REFERENCE
    assert Replay((), Raise(), play_through=Street.RIVER).act(spot, None) == raise_to
