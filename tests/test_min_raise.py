"""Check the restricted preflop game's action tree, chip payoffs, and solver wiring."""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments import preflop_min_raise
from poker_lab.engine import SeatedPlayer, TableSimulator
from poker_lab.engine.agent import Agent
from poker_lab.games.evaluate import expected_value, exploitability, exploitability_report
from poker_lab.games.min_raise import (
    MinRaiseGame,
    MinRaiseRanges,
    closed_form_best_responses,
    decision_values,
    push_fold_in_larger_game,
)
from poker_lab.games.policy import TabularPolicy
from poker_lab.games.preflop import CLASS_INDEX, CLASSES, N_DEALS, Matchups
from poker_lab.games.push_fold import PushFoldGame
from poker_lab.games.tree import compile_tree
from poker_lab.play.pushfold import table
from poker_lab.solvers.cfr import CFRSolver
from poker_lab.solvers.lp import solve_lp
from poker_lab.strategy.min_raise import min_raise_menu, min_raise_spot


@pytest.fixture
def toy_matchups():
    # Two equally likely classes with a controlled equity edge for AA.
    shape = (len(CLASSES),) * 2
    counts = np.zeros(shape, dtype=float)
    equity = np.full(shape, 0.5)
    aa, kk = CLASS_INDEX["AA"], CLASS_INDEX["KK"]
    for i in (aa, kk):
        for j in (aa, kk):
            counts[i, j] = N_DEALS / 4
    equity[aa, kk], equity[kk, aa] = 0.8, 0.2
    return Matchups(CLASSES, counts, equity, np.zeros(shape), {})


def test_min_raise_lines_and_payoffs(toy_matchups):
    game = MinRaiseGame(10, toy_matchups)
    deal = game.next_state(game.initial_state(), "AA|KK")
    raised = game.next_state(deal, "r")
    shoved = game.next_state(raised, "s")
    assert game.legal_actions(deal) == ("f", "p", "r")
    assert game.legal_actions(raised) == ("f", "s")
    assert game.legal_actions(shoved) == ("f", "c")
    assert [game.information_set(state) for state in (deal, raised, shoved)] == [
        "AA|",
        "KK|r",
        "AA|rs",
    ]
    assert game.utility(game.next_state(raised, "f")) == 1
    assert game.utility(game.next_state(shoved, "f")) == -2
    assert game.utility(game.next_state(shoved, "c")) == pytest.approx(6)
    assert game.utility(game.next_state(shoved, "c")) == game.utility(
        game.next_state(game.next_state(deal, "p"), "c")
    )


def test_restricting_actions_reproduces_push_fold(toy_matchups):
    full = compile_tree(PushFoldGame(20, toy_matchups))
    restricted = compile_tree(MinRaiseGame(20, toy_matchups, allow_min_raise=False))
    expected = solve_lp(full)
    actual = solve_lp(restricted)
    assert actual.value == expected.value
    np.testing.assert_array_equal(actual.policy.probs, expected.policy.probs)
    np.testing.assert_array_equal(restricted.utility, full.utility)


def test_mock_preflop_lp_and_cfr_agree(toy_matchups):
    tree = compile_tree(MinRaiseGame(20, toy_matchups))
    solution = solve_lp(tree)
    assert exploitability(solution.policy) < 1e-7
    cfr = CFRSolver(tree)
    cfr.iterate(1000)
    assert expected_value(cfr.average_policy()) == pytest.approx(solution.value, abs=1e-3)
    assert exploitability(cfr.average_policy()) < 1e-3


def test_action_values_condition_on_the_opponents_public_action(toy_matchups):
    aa, kk = CLASS_INDEX["AA"], CLASS_INDEX["KK"]
    shove, raise_, calls, reshove, call_reshove = np.zeros((5, len(CLASSES)))
    shove[aa], raise_[kk] = 1, 1
    calls[aa], calls[kk] = 0.5, 1
    reshove[kk], call_reshove[kk] = 1, 0.25
    ranges = MinRaiseRanges(shove, raise_, calls, reshove, call_reshove)
    values = decision_values(10, ranges, toy_matchups)

    # AA's opponent calls half the time with AA and always with KK.
    assert values[""]["p"][aa] == pytest.approx(3.25)
    # Only KK re-shoves. AA is worth 6 when calling and wins the big blind otherwise.
    assert values["rs"]["c"][aa] == pytest.approx(6)
    assert values[""]["r"][aa] == pytest.approx(3.5)
    # When KK faces the opening shove, only AA could have shoved.
    assert values["p"]["c"][kk] == pytest.approx(-6)
    # After a min-raise, the big blind wins 2 when KK folds and 6 when it calls.
    assert values["r"]["s"][aa] == pytest.approx(3)

    reshove[:] = 0
    values = decision_values(10, ranges, toy_matchups)
    assert np.isnan(values["rs"]["c"][aa])
    assert values[""]["r"][aa] == 1


def test_closed_form_best_responses_reproduce_tree_with_and_without_raise_reach(toy_matchups):
    tree = compile_tree(MinRaiseGame(20, toy_matchups))
    shove = np.full(len(CLASSES), 0.6)
    calls = np.full(len(CLASSES), 0.4)
    for policy in (TabularPolicy.uniform(tree), push_fold_in_larger_game(tree, shove, calls)):
        calculated = closed_form_best_responses(20, policy, toy_matchups)
        assert calculated == pytest.approx(exploitability_report(policy).br_values, abs=1e-12)


def test_real_table_maps_min_raise_reshove_and_call():
    visited = []

    class ScriptedSeat(Agent):
        def act(self, view, rng):
            stack, history = min_raise_spot(view.public, view.seat)
            menu = min_raise_menu(history, view.legal)
            visited.append((stack, history, tuple(menu)))
            return menu[{"": "r", "r": "s", "rs": "c"}[history]]

    sim = TableSimulator(
        table(),
        [SeatedPlayer(0, "you", ScriptedSeat()), SeatedPlayer(1, "model", ScriptedSeat())],
        seed=99,
        starting_stack=1500,
        button_seat=0,
    )
    hand = sim.play_hand()
    assert visited == [(15, "", ("f", "p", "r")), (15, "r", ("f", "s")), (15, "rs", ("f", "c"))]
    assert [move.total_bet for move in hand.actions if move.action_type.is_decision] == [
        200,
        1500,
        1500,
    ]


def test_benchmark_resumes_a_depth_with_the_original_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(preflop_min_raise, "_source_hash", lambda: "first-snapshot")
    monkeypatch.setattr(preflop_min_raise, "verify_disabled_branch", lambda: True)
    completed_exact, played = [], []
    interrupted = True

    def exact(stack, iterations):
        completed_exact.append(stack)
        return {"stack": stack, "iterations": iterations}

    def full_holdem(stack, seed, deals, flop_sample):
        played.append(stack)
        if interrupted and stack == 15:
            raise InterruptedError("stopped before the depth finished")
        return {"stack": stack, "deals": deals}

    monkeypatch.setattr(preflop_min_raise, "exact_row", exact)
    monkeypatch.setattr(preflop_min_raise, "full_holdem_row", full_holdem)
    args = {"stacks": (10, 15), "deals": 2, "cfr_iterations": 1}
    with pytest.raises(InterruptedError):
        preflop_min_raise.run(98, tmp_path, **args)
    checkpoint = tmp_path / ".min_raise_progress.json"
    progress = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert [row["stack"] for row in progress["exact"]] == [10, 15]
    assert [row["stack"] for row in progress["full_holdem"]] == [10]
    with pytest.raises(ValueError, match="different seed"):
        preflop_min_raise.run(99, tmp_path, resume=True, **args)
    monkeypatch.setattr(preflop_min_raise, "_source_hash", lambda: "edited")
    with pytest.raises(ValueError, match="different source_sha256"):
        preflop_min_raise.run(98, tmp_path, resume=True, **args)

    monkeypatch.setattr(preflop_min_raise, "_source_hash", lambda: "first-snapshot")
    interrupted = False
    out = preflop_min_raise.run(98, tmp_path, resume=True, **args)
    assert not checkpoint.exists()
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["metadata"] == progress["metadata"]
    assert completed_exact == [10, 15]
    assert played == [10, 15, 15]
    assert [row["stack"] for row in result["full_holdem"]] == [10, 15]
    with pytest.raises(ValueError, match="completed result already exists"):
        preflop_min_raise.run(98, tmp_path, **args)
