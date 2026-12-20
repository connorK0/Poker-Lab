import numpy as np
import pytest

from experiments import holdem_betting_model
from experiments.holdem_betting_correction import check_unaffected
from experiments.holdem_betting_model import (
    Job,
    assess,
    computed_choice,
    decide,
    evaluate,
    fit,
    head_targets,
    network_choice,
    practice_engine,
    scored,
)
from poker_lab.bots import Archetype
from poker_lab.bots.archetypes import mean_params
from poker_lab.strategy.baselines import PotOddsStrategy


def test_a_shared_minimum_raise_labels_both_raise_heads():
    # Heads are fold, half-pot, pot-size and all-in; check or call has none.
    target, mask = head_targets([(), ("half", "pot"), ("all_in",)], [0.0, 1.5, -4.0])
    assert target.tolist() == [0, 1.5, 1.5, -4]
    assert mask.tolist() == [False, True, True, True]


def test_the_network_chooses_from_its_menu_and_checks_when_nothing_gains():
    # Actions: check or call, half-pot, all-in, and pot odds' own raise (not a network head).
    row = {"heads": [[], ["half"], ["all_in"], []], "on_menu": [True, True, True, False]}
    assert network_choice(row, np.array([0.0, -1.0, 0.0, -2.0])) == 0
    assert network_choice(row, np.array([0.0, 0.5, 0.0, 2.0])) == 2


def test_a_mixed_choice_scores_its_expected_gain():
    assert scored({"gains": [0.0, 2.0, -1.0]}, {1: 0.8, 0: 0.2}) == pytest.approx(1.6)


def labeled(x0, rng):
    """Half-pot gains 3 bb per unit of the first feature; nothing else is labeled."""
    return {
        "x": np.array([x0, rng.normal()], dtype=np.float32),
        "target": np.array([0, 3 * x0, 0, 0], dtype=np.float32),
        "mask": np.array([False, True, False, False]),
    }


def test_a_fitted_network_raises_only_when_raising_gains():
    rng = np.random.default_rng(0)
    train = [labeled(rng.normal(), rng) for _ in range(400)]
    val = [labeled(rng.normal(), rng) for _ in range(100)]
    predict_rows, info = fit(train, val, seed=1, epochs=80, patience=10)
    assert info["epochs"] > 0

    def test_row(x0):
        row = labeled(x0, rng)
        gain = 3 * x0
        return {
            **row,
            "street": "flop",
            "heads": [[], ["half"]],
            "on_menu": [True, True],
            "gains": [0.0, gain],
            "oracle": max(gain, 0.0),
            "choices": {"computed": {0: 1.0}, "pot_odds": {1: 0.5, 0: 0.5}, "known": {1: 1.0}},
        }

    tests = [{"rows": [test_row(x) for x in (1.0, -1.0, 1.5)]} for _ in range(3)]
    result = assess(tests, predict_rows)
    # The network raises at +1 and +1.5 and checks at -1: (3 + 0 + 4.5) / 3 = 2.5 bb.
    assert result["gain"]["network"]["estimate"] == pytest.approx(2.5)
    assert result["gain"]["computed"]["estimate"] == 0
    assert result["gain"]["known"]["estimate"] == pytest.approx(1.5)
    assert result["gaps"]["oracle_minus_network"]["estimate"] == pytest.approx(0)
    assert result["label_r2"]["estimate"] > 0.9


def test_the_network_advances_only_when_both_paired_gains_are_clearly_positive():
    def cell(estimate, lower):
        return {"estimate": estimate, "lower": lower, "upper": 2 * estimate - lower}

    def results(lower_vs_computed):
        full = {
            "gain": {"network": cell(2.0, 1.0)},
            "gaps": {
                "network_minus_computed": cell(0.6, lower_vs_computed),
                "network_minus_pot_odds": cell(1.5, 0.8),
                "known_minus_network": cell(0.5, 0.2),
            },
            "label_r2": cell(0.5, 0.4),
        }
        return {"full": full, "half_opponents": {"gain": {"network": cell(1.9, 1.0)}}}

    checks, advance = decide(results(0.1))
    assert advance
    assert checks == {"P1": True, "P2": True, "P3": True, "P4": True}
    assert not decide(results(-0.1))[1]


def test_the_computed_opponent_starts_every_test_decision_without_an_earlier_hand(monkeypatch):
    # Each decision is dealt at a new table, so the hand ids repeat and cannot trigger a reset.
    seen = []

    def label(spot, truth, engine, draws, seed):
        baseline = PotOddsStrategy(seed=seed).action_distribution(spot)
        chosen = computed_choice(engine, baseline, spot)
        seen.append((spot.public.hand_id, chosen))
        assert chosen == computed_choice(practice_engine(), baseline, spot)
        return {"heads": [], "on_menu": [], "gains": []}

    monkeypatch.setattr(holdem_betting_model, "label_test", label)
    evaluate(Job("test", "lag", mean_params(Archetype.LAG), 3, 12, 2))
    assert len({hand_id for hand_id, _ in seen}) == 1


def test_the_correction_stops_when_an_unaffected_gain_moves():
    def result(pot_odds):
        cell = {"estimate": 1.0, "lower": 0.5, "upper": 1.5}
        gain = {name: dict(cell) for name in ("network", "pot_odds", "known", "oracle")}
        gain["pot_odds"]["estimate"] = pot_odds
        return {"gain": gain}

    assert check_unaffected(result(1.0), result(1.0))["pot_odds"] == 0
    with pytest.raises(ValueError, match="same decisions"):
        check_unaffected(result(1.0), result(1.01))
