"""The learned betting network as a practice-page player (`betting_network`)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from experiments import holdem_betting_model as model
from experiments import holdem_betting_round2 as round2
from poker_lab.bots import ARCHETYPES, ParametricBot, sample_params
from poker_lab.engine import SeatedPlayer, TableSimulator
from poker_lab.engine.agent import Agent, Decision
from poker_lab.exploit.lbr.equity import EquityCache
from poker_lab.play import holdem
from poker_lab.strategy import betting_network as bn


@pytest.fixture(scope="module")
def arrays():
    return bn.load_weights()


class Recorder(Agent):
    """Plays through ``agent`` and keeps every view it was shown."""

    def __init__(self, agent):
        self.agent, self.views = agent, []

    def act(self, view, rng):
        self.views.append(view)
        return self.agent.act(view, rng)


def _views(arrays, hands=12, seed=31):
    """Decisions the network meets against assorted bots, at uneven stacks."""
    rng = np.random.default_rng(seed)
    views = []
    for i in range(hands):
        archetype = ARCHETYPES[i % len(ARCHETYPES)]
        hero = Recorder(bn.NetworkPlayer(arrays, seed=i))
        short = int(rng.integers(10, 390))
        sim = TableSimulator(
            holdem.table(2),
            [
                SeatedPlayer(0, "network", hero),
                SeatedPlayer(1, "bot", ParametricBot(sample_params(archetype, rng))),
            ],
            seed=seed + i,
            starting_stack={0: short, 1: 400 - short},
            button_seat=i % 2,
        )
        hand = sim.play_hand()
        assert sum(hand.net_results().values()) == 0
        views += hero.views
    return views


def test_weights_are_the_pinned_registered_network(arrays, tmp_path):
    assert sum(k.endswith("_w0") for k in arrays) == 5
    assert arrays["mean"].shape == (27,)
    bad = tmp_path / "net.npz"
    bad.write_bytes(bn.WEIGHTS.read_bytes()[:-1] + b"x")
    with pytest.raises(bn.NetworkUnavailable, match="pinned"):
        bn.load_weights(bad)
    with pytest.raises(bn.NetworkUnavailable, match="cannot read"):
        bn.load_weights(tmp_path / "missing.npz")


def test_player_matches_the_experiment_that_qualified_it(arrays):
    """Same features, same predictions, same action as the experiment's NetworkAgent."""
    views = [v for v in _views(arrays, hands=40) if v.legal.can_bet_or_raise]
    assert len(views) > 30
    ours = bn.NetworkPlayer(arrays, seed=0)
    theirs = round2.NetworkAgent(arrays, seed=0)
    equity = EquityCache(flop_sample=bn.MENU.flop_sample)
    streets = set()
    for view in views:
        x = bn.features(view, equity)
        np.testing.assert_array_equal(x, model.features(view, equity))
        np.testing.assert_array_equal(
            bn.forward(arrays, x[None, :]), round2.forward(arrays, x[None, :])
        )
        assert ours.choose(view) == theirs.act(view, random.Random(0))
        streets.add(view.public.street)
    assert len(streets) >= 2


def test_every_action_is_legal_and_fast(arrays):
    hero = bn.NetworkPlayer(arrays, seed=3)
    rng = np.random.default_rng(5)
    for i in range(20):
        sim = TableSimulator(
            holdem.table(2),
            [
                SeatedPlayer(0, "network", hero),
                SeatedPlayer(1, "bot", ParametricBot(sample_params(ARCHETYPES[i % 5], rng))),
            ],
            seed=200 + i,
            starting_stack={0: (1, 2, 3, 5, 199)[i % 5], 1: 400 - (1, 2, 3, 5, 199)[i % 5]},
            button_seat=i % 2,
        )
        hand = sim.play_hand()  # the engine raises IllegalActionError on an illegal action
        assert sum(hand.net_results().values()) == 0
    summary = hero.summary()
    assert summary["decisions"] == summary["network"] + summary["no_raise"] + summary["errors"]
    assert summary["errors"] == 0
    assert summary["ms_p95"] < 1000


def test_player_keeps_nothing_between_hands(arrays):
    """The firewall: one view in, one action out, and no hook to see completed hands."""
    assert bn.NetworkPlayer.hand_completed is Agent.hand_completed
    view = next(v for v in _views(arrays, hands=4) if v.legal.can_bet_or_raise)
    first = bn.NetworkPlayer(arrays, seed=0)
    for v in _views(arrays, hands=4, seed=7):
        first.act(v, random.Random(1))
    assert first.choose(view) == bn.NetworkPlayer(arrays, seed=9).choose(view)


def test_an_error_plays_pot_odds_for_that_decision(arrays, monkeypatch):
    view = next(v for v in _views(arrays, hands=4) if v.legal.can_bet_or_raise)
    player = bn.NetworkPlayer(arrays, seed=0)
    monkeypatch.setattr(player, "choose", lambda _: 1 / 0)
    decision = player.act(view, random.Random(0))
    assert isinstance(decision, Decision)
    assert player.stats["errors"] == 1


def test_page_falls_back_to_the_computed_opponent(monkeypatch):
    pid, agent, info = holdem.opponents("network", 1, seed=5, engine="none")[0]
    assert (pid, info["kind"]) == ("network", "learned")
    assert isinstance(agent, bn.NetworkPlayer)

    def unavailable():
        raise bn.NetworkUnavailable("cannot read the betting network: gone")

    monkeypatch.setattr(holdem, "load_weights", unavailable)
    pid, agent, info = holdem.opponents("network", 1, seed=5, engine="none")[0]
    assert (pid, info["kind"]) == ("model", "computed")
    assert "computed opponent" in info["fallback"]
    with pytest.raises(ValueError, match="heads-up"):
        holdem.opponents("network", 5, seed=5, engine="none")
