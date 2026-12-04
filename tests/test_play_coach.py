"""Check coach costs against explicit blocked deal enumeration and saved practice hands."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from poker_lab.engine import SeatedPlayer, TableSimulator
from poker_lab.engine.agent import Agent, Decision
from poker_lab.games.min_raise import MinRaiseRanges, decision_values
from poker_lab.games.preflop import CLASS_INDEX, CLASSES, combos, load_matchups
from poker_lab.games.push_fold import BB, SB, hand_gains
from poker_lab.play import pushfold
from poker_lab.play.coach import (
    MIN_RAISE_MODEL_RANGES,
    MODEL_RANGES,
    _cost,
    coach_report,
    encode_min_raise_ranges,
    score_hand,
    score_min_raise_hand,
)
from poker_lab.play.data import DataDir
from poker_lab.schema import FULL_DECK, redact_hole_cards
from poker_lab.strategy import PushFoldStrategy, StrategyAgent, fixed_ranges, nash_ranges


@pytest.mark.parametrize("cls", ["AA", "AKs", "72o"])
def test_gains_match_enumerated_opponent_combos(cls):
    equity = load_matchups().equity
    probabilities = np.linspace(0.01, 0.99, len(CLASSES))
    stack = 12
    push, call = probabilities, probabilities[::-1]
    sb, bb = hand_gains(stack, push, call)
    k = CLASS_INDEX[cls]
    held = set(combos(cls)[0])
    sb_payoffs, bb_payoffs, bb_weights = [], [], []
    for i, other in enumerate(CLASSES):
        for combo in combos(other):
            if held.intersection(combo):
                continue
            showdown = stack * (2 * equity[k, i] - 1)
            sb_payoffs.append(call[i] * showdown + (1 - call[i]))
            bb_payoffs.append(push[i] * showdown)
            bb_weights.append(push[i])
    assert sb[k] == pytest.approx(sum(sb_payoffs) / len(sb_payoffs) + 0.5)
    assert bb[k] == pytest.approx(sum(bb_payoffs) / sum(bb_weights) + 1)


@pytest.mark.parametrize("stack", [5, 10, 20])
def test_equilibrium_support_has_zero_cost_including_mixed_actions(stack):
    push, call = nash_ranges(stack)
    gains = hand_gains(stack, push, call)
    mixed = 0
    for player, probabilities in ((SB, push), (BB, call)):
        for p, gain in zip(probabilities, gains[player], strict=True):
            if p > 0:
                assert _cost(gain, True) == 0
            if p < 1:
                assert _cost(gain, False) == 0
            mixed += 0 < p < 1
    if stack in (5, 10):
        assert mixed > 0


def test_only_saved_pushfold_hands_contribute_and_model_coverage_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setenv("POKER_LAB_PLAY_DIR", str(tmp_path))
    data = DataDir()
    n = len(CLASSES)
    zeros, ones = np.zeros(n), np.ones(n)
    hero = StrategyAgent(PushFoldStrategy(fixed_ranges(zeros, zeros)))
    model = StrategyAgent(PushFoldStrategy(fixed_ranges(ones, zeros)))
    sim = TableSimulator(
        pushfold.table(),
        [SeatedPlayer(0, "you", hero), SeatedPlayer(1, "model", model)],
        seed=98,
        starting_stack=1000,
    )
    hands = list(sim.play(4))
    old_session = "pf-20261120-120000-0001"
    new_session = "pf-20261121-120000-0001"
    data.append_hand(old_session, hands[0])
    played = json.dumps([ones.tolist(), zeros.tolist()])
    for hand in hands[1:]:
        data.append_hand(
            new_session,
            replace(
                hand,
                metadata=dict(hand.metadata)
                | {
                    MODEL_RANGES: played,
                },
            ),
        )
    trashed = data.root / "deleted" / old_session
    trashed.mkdir(parents=True)
    (trashed / "backup.jsonl").write_bytes(data.hands_path(old_session).read_bytes())
    (data.sessions / "not-yours-review-test-2026-11-10.jsonl").write_bytes(
        data.hands_path(old_session).read_bytes()
    )
    data.append_hand("nl-20261122-120000-0001", hands[0])
    report = coach_report(data)
    assert report["hands"] == report["decisions"] == 4
    assert [row["session_id"] for row in report["sessions"]] == [old_session, new_session]
    assert report["model_scored"] == 3
    assert report["model_per_100"] is None
    assert report["sessions"][1]["model_per_100"] == pytest.approx(report["model_bb"] * 100 / 3)
    assert report["rows"][0]["model_bb"] is None
    for grid in report["grids"].values():
        assert len(grid) == 13
        assert {cell["class"] for row in grid for cell in row} == set(CLASSES)
    for hand, row in zip(hands[1:], report["rows"][1:], strict=True):
        if row["role"] == "Push":  # The model always folds to a push, so folding costs 1.5 bb.
            assert row["model_bb"] == pytest.approx(1.5)
        else:
            k = CLASS_INDEX[row["class"]]
            assert row["model_bb"] == pytest.approx(max(0, hand_gains(10, ones, zeros)[BB][k]))
        opponent = hand.seat_of("model")
        redacted = tuple(hole for hole in hand.hole_cards if hole.seat != opponent)
        assert score_hand(replace(hand, hole_cards=redacted)) == score_hand(hand)


def test_restricted_coach_counts_two_decisions_but_one_hand(tmp_path, monkeypatch):
    monkeypatch.setenv("POKER_LAB_PLAY_DIR", str(tmp_path))
    data = DataDir()

    class MinRaiseThenFold(Agent):
        def act(self, view, rng):
            return Decision.fold() if view.legal.call_amount > 50 else Decision.bet_raise(200)

    class Reshove(Agent):
        def act(self, view, rng):
            return Decision.bet_raise(view.legal.max_raise_to)

    zero, one = np.zeros(len(CLASSES)), np.ones(len(CLASSES))
    ranges = MinRaiseRanges(zero, zero, zero, one, zero)
    values = decision_values(10, ranges)
    monkeypatch.setattr("poker_lab.play.coach._min_raise_values", lambda _: values)
    sim = TableSimulator(
        pushfold.table(),
        [SeatedPlayer(0, "you", MinRaiseThenFold()), SeatedPlayer(1, "model", Reshove())],
        seed=99,
        starting_stack=1000,
        button_seat=0,
        metadata={MIN_RAISE_MODEL_RANGES: encode_min_raise_ranges(ranges)},
    )
    deck = ["7d", "2c", "As", "Ah"]
    hand = sim.play_hand(deck=deck + [card for card in FULL_DECK if card not in deck])
    scores = score_min_raise_hand(hand)
    assert scores == score_min_raise_hand(redact_hole_cards(hand, 0))
    session = "mr-20261121-120000-0001"
    data.append_hand(session, hand)
    report = coach_report(data, "minraise")
    assert report["hands"] == 1
    assert report["decisions"] == report["model_scored"] == 2
    assert [row["role"] for row in report["rows"]] == ["Open", "Face re-shove"]
    assert all(row["class"] == "AA" for row in report["rows"])
    assert [row["action"] for row in report["rows"]] == ["Min-raise", "Fold"]
    assert report["rows"][0]["equilibrium_bb"] == 0
    assert report["rows"][1]["equilibrium_bb"] > 0
    assert report["equilibrium_per_100"] == pytest.approx(100 * report["equilibrium_bb"])
