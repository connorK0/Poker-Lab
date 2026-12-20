import functools
import random

import numpy as np
import pytest

from experiments import holdem_betting_model
from experiments import holdem_betting_round2 as round2
from experiments.holdem_betting_model import HEADS, STREETS, practice_engine, source_spot
from experiments.holdem_betting_round2 import NetworkAgent, look_ahead, play_hands
from experiments.holdem_value_audit import pot_odds
from poker_lab.bots import Archetype
from poker_lab.bots.archetypes import mean_params
from poker_lab.engine.agent import Agent
from poker_lab.exploit.lbr.models import ParametricBotModel
from poker_lab.schema import Street


@pytest.fixture(scope="module")
def truth():
    return ParametricBotModel(mean_params(Archetype.TAG), equity_samples=200)


def constant_network(inputs, gains):
    """A network that predicts the same gain for each head everywhere."""
    return {
        "mean": np.zeros(inputs, dtype=np.float32),
        "std": np.ones(inputs, dtype=np.float32),
        "scale": np.float32(1),
        "net0_w0": np.zeros((len(HEADS), inputs), dtype=np.float32),
        "net0_b0": np.asarray(gains, dtype=np.float32),
    }


class Recorder(Agent):
    def __init__(self, agent):
        self.agent, self.spots = agent, []

    def act(self, view, rng):
        decision = self.agent.act(view, random.Random(0))
        self.spots.append((view, decision))
        return decision


def test_a_player_kept_across_hands_acts_like_a_new_one(truth):
    """The bug of Step 64: a reused computed player must not carry over an earlier range."""
    kept = Recorder(practice_engine())
    play_hands(kept, truth, 98, 6)
    first = {}
    for view, _ in kept.spots:
        first.setdefault(view.public.hand_id, view.hole_cards)
        assert first[view.public.hand_id] == view.hole_cards
    assert len({view.public.hand_id[:3] for view, _ in kept.spots}) == 2
    for view, decision in kept.spots:
        assert practice_engine().act(view, random.Random(0)) == decision


def test_a_hybrid_rebuilds_its_look_ahead_when_a_hand_id_repeats(truth):
    agent = NetworkAgent(constant_network(35, [0, 0, 0, 0]), 0, hybrid=True)
    rng = np.random.default_rng(3)
    spots = [source_spot(truth, rng) for _ in range(5)]
    assert len({s.public.hand_id for s in spots}) == 1
    for spot in spots:
        np.testing.assert_array_equal(agent.inputs(spot)[27:], look_ahead(practice_engine(), spot))


def test_the_network_player_takes_its_best_action_or_checks(truth):
    spot = source_spot(truth, np.random.default_rng(1))
    raises = NetworkAgent(constant_network(27, [-1, 0.5, 1, 9]), 0).act(spot, None)
    passes = NetworkAgent(constant_network(27, [-1, -1, -1, -1]), 0).act(spot, None)
    assert raises.to_amount == spot.legal.max_raise_to
    assert passes == round2.REFERENCE


def test_labels_let_the_given_network_finish_the_hand(truth, monkeypatch):
    spot = source_spot(truth, np.random.default_rng(1))
    built = []

    class Counted(NetworkAgent):
        def __init__(self, arrays, seed):
            built.append(seed)
            super().__init__(arrays, seed)

    monkeypatch.setattr(round2, "NetworkAgent", Counted)
    arrays = constant_network(27, [-1, -1, -1, -1])
    row = round2.label_round2(spot, truth, 4, 7, arrays=arrays)
    assert len(built) >= 4
    assert row["mask"].any()
    assert row["look_ahead"].shape == (2 * len(HEADS),)


def test_pot_odds_sources_a_street_the_network_never_reaches(truth, monkeypatch):
    """A player who is all-in at its first decision never acts on the river."""
    monkeypatch.setattr(holdem_betting_model, "SOURCE_HANDS", 60)
    shoves = functools.partial(NetworkAgent, constant_network(27, [-1, -1, -1, 9]))
    river = next(s for s in range(99) if np.random.default_rng(s).integers(len(STREETS)) == 3)
    spot = source_spot(truth, np.random.default_rng(river), shoves)
    assert spot.public.street is Street.RIVER
    assert spot.legal.can_bet_or_raise


def test_pot_odds_and_the_network_share_the_labeled_decisions():
    arrays = constant_network(27, [0, 0, 0, 0])
    assert isinstance(round2.source_player(arrays, 1), NetworkAgent)
    assert type(round2.source_player(arrays, 2)) is type(pot_odds(2))


def test_risk_labels_charge_each_result_for_its_square(truth, monkeypatch):
    """An action that swings 100 bb for nothing loses to checking; only the risk target says so."""
    spot = source_spot(truth, np.random.default_rng(1))

    def replayed(spot, truth, actions, draws, seed, hero):
        ev, raw = np.zeros((2, len(actions))), np.zeros((2, len(actions)))
        shove = next(i for i, a in enumerate(actions) if a.to_amount == spot.legal.max_raise_to)
        ev[:, shove], raw[:, shove] = 1.0, (100.0, -100.0)
        return {"allin_ev": ev, "raw": raw}

    monkeypatch.setattr(round2, "replay_values", replayed)
    row = round2.label_round2(spot, truth, 2, 7, arrays=None)
    shove = HEADS.index("all_in")
    assert row["target"][shove] == pytest.approx(1)
    assert row["risk_target"][shove] == pytest.approx(1 - round2.RISK * 100**2)


@pytest.mark.parametrize("extra", [[], ["--quick"]])
def test_the_registered_seed_refuses_another_network_or_the_quick_plan(
    tmp_path, monkeypatch, extra
):
    other = tmp_path / "other.npz"
    np.savez(other, x=np.zeros(1))
    argv = ["round2", "--seed", "2026", "--network", str(other), *extra]
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(round2, "run", lambda *a: pytest.fail("the run started"))
    with pytest.raises(SystemExit):
        round2.main()
