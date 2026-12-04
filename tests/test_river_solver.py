"""Known poker solutions and independent checks for the weighted river solver."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from poker_lab.games.base import CHANCE, Game
from poker_lab.games.evaluate import expected_value, exploitability
from poker_lab.games.policy import TabularPolicy
from poker_lab.games.river import RiverAction, RiverDeal, RiverNode, parse_range, river_tree
from poker_lab.games.tree import compile_tree
from poker_lab.play.river import solve_spot
from poker_lab.schema.cards import parse_cards
from poker_lab.solvers.lp import solve_lp
from poker_lab.solvers.river import RiverSolver

BOARD = parse_cards("2c 3d 7h 8s Tc")


class EnumeratedRiver(Game):
    """Tiny independent private-deal expansion for the standard sequence-form LP."""

    def __init__(self, root, deal):
        self.root = root
        self.deal = deal
        w0, w1 = deal.weights
        pairs = itertools.product(np.flatnonzero(w0), np.flatnonzero(w1))
        self.outcomes = tuple(
            (f"{i},{j}", w0[i] * w1[j] / deal.joint_mass())
            for i, j in pairs
            if not set(deal.cards[:, i]).intersection(deal.cards[:, j])
        )

    def initial_state(self):
        return None

    def is_terminal(self, state):
        return state is not None and state[0].actor is None

    def current_player(self, state):
        return CHANCE if state is None else state[0].actor

    def legal_actions(self, state):
        return tuple(action.label for action in state[0].actions)

    def chance_outcomes(self, state):
        return self.outcomes

    def next_state(self, state, action):
        if state is None:
            i, j = map(int, action.split(","))
            return self.root, (i, j)
        node, hands = state
        return next(move.child for move in node.actions if move.label == action), hands

    def utility(self, state):
        node, (i, j) = state
        return node.payoff * (
            np.sign(self.deal.ranks[j] - self.deal.ranks[i]) if node.showdown else 1
        )

    def information_set(self, state):
        node, hands = state
        return f"{node.history}|{hands[node.actor]}"


def test_range_weights_and_board_removal():
    first = parse_range("aa:2, Aks:0.5, QdJh:3")
    np.testing.assert_array_equal(np.unique(first, return_counts=True)[1], [1315, 4, 6, 1])
    with pytest.raises(ValueError, match="twice"):
        parse_range("AA,AsAd")
    with pytest.raises(ValueError, match="no compatible"):
        RiverDeal.from_ranges(BOARD, parse_range("AsKs"), parse_range("AsQs"))
    with pytest.raises(ValueError, match="after board blockers"):
        RiverDeal.from_ranges(BOARD, parse_range("2cKs"), parse_range("AsQs"))


def test_mass_and_rank_sweep_equal_explicit_blocked_pairs():
    deal = RiverDeal.from_ranges(BOARD, parse_range("AA,AKs:0.2,JTs"), parse_range("AJs,KK,QdJh"))
    weights = deal.weights[1]
    brute_mass, brute_margin = [], []
    for i, cards in enumerate(deal.cards.T):
        live = [j for j, other in enumerate(deal.cards.T) if not set(cards).intersection(other)]
        brute_mass.append(sum(weights[live]))
        brute_margin.append(sum(weights[live] * np.sign(deal.ranks[live] - deal.ranks[i])))
    np.testing.assert_allclose(deal.compatible_mass(weights), brute_mass, atol=1e-15)
    np.testing.assert_allclose(deal.showdown_mass(weights), brute_margin, atol=1e-15)


def test_blocking_a_large_weight_does_not_erase_a_small_legal_deal():
    deal = RiverDeal.from_ranges(BOARD, parse_range("AsKs"), parse_range("AsQs,QhJh:1e-20"))
    hero = np.flatnonzero(deal.weights[0])[0]
    surviving = deal.compatible_mass(deal.weights[1])[hero]
    assert surviving == pytest.approx(1e-20, abs=0)
    assert deal.showdown_mass(deal.weights[1])[hero] == surviving
    solver = RiverSolver(river_tree(10, 0), deal)
    assert solver.solution(10).value == 10


def test_polarized_one_size_matches_the_closed_form_and_lp():
    root = RiverNode(
        (),
        0,
        (
            RiverAction("Check", RiverNode(("Check",), payoff=5, showdown=True)),
            RiverAction(
                "Bet",
                RiverNode(
                    ("Bet",),
                    1,
                    (
                        RiverAction("Fold", RiverNode(("Bet", "Fold"), payoff=5)),
                        RiverAction("Call", RiverNode(("Bet", "Call"), payoff=15, showdown=True)),
                    ),
                ),
                10,
            ),
        ),
    )
    deal = RiverDeal.from_ranges(BOARD, parse_range("AsAd,5c4c"), parse_range("9d9s"))
    solver = RiverSolver(root, deal)
    solver.iterate(1200)
    result = solver.solution(10)
    lp = solve_lp(compile_tree(EnumeratedRiver(root, deal)))
    oop_bets = result.policy[()][1] * deal.weights[0]
    bluff = np.argmax(np.where(deal.weights[0] > 0, deal.ranks, -1))
    caller = np.flatnonzero(deal.weights[1])[0]
    assert oop_bets[bluff] / oop_bets.sum() == pytest.approx(1 / 3, abs=0.002)
    assert result.policy[("Bet",)][1, caller] == pytest.approx(0.5, abs=0.002)
    assert result.value == pytest.approx(lp.value + 5, abs=0.01)
    assert result.exploitability < 0.01


def test_full_betting_tree_evaluation_matches_explicit_tree_and_lp():
    root = river_tree(10, 18)
    deal = RiverDeal.from_ranges(
        BOARD, parse_range("AsAd,5c4c,KsKh"), parse_range("9d9s,AsKs,4c6c")
    )
    solver = RiverSolver(root, deal)
    solver.iterate(1600)
    result = solver.solution(10)
    tree = compile_tree(EnumeratedRiver(root, deal))
    policies = {
        f"{node.history}|{i}": dict(
            zip(
                (move.label for move in node.actions),
                result.policy[node.history][:, i],
                strict=True,
            )
        )
        for node in solver.nodes
        for i in range(len(deal.combos))
    }
    profile = TabularPolicy.from_mapping(
        tree, {key: weights for key, weights in policies.items() if key in tree.infoset_index}
    )
    np.testing.assert_allclose(result.value, expected_value(profile) + 5, atol=1e-12)
    np.testing.assert_allclose(result.exploitability, exploitability(profile), atol=1e-12)
    assert result.value == pytest.approx(solve_lp(tree).value + 5, abs=0.03)
    assert result.exploitability < 0.03


def test_symmetric_ranges_on_a_board_that_plays_split_the_pot():
    spot = {
        "board": "As Ks Qs Js Ts",
        "oop": "AA,KK,72o",
        "ip": "AA,KK,72o",
        "pot": 10,
        "oop_stack": 5,
        "ip_stack": 40,
        "iterations": 150,
    }
    report = solve_spot(spot)
    assert report["effective_stack"] == 5
    assert report["oop_value"] == pytest.approx(5, abs=1e-3)
    assert report["ip_value"] == pytest.approx(5, abs=1e-3)
    assert report["exploitability"] < 1e-3
    assert [a["label"] for a in report["decisions"][0]["actions"]] == ["Check", "All-in"]


def test_full_ranges_keep_every_non_board_combo_with_finite_values():
    full = parse_range("*")
    deal = RiverDeal.from_ranges(BOARD, full, full)
    assert len(deal.combos) == 1081
    solver = RiverSolver(river_tree(10, 20), deal)
    solver.iterate(3)
    result = solver.solution(10)
    assert np.isfinite(result.combo_values).all()
    assert 0 <= result.value <= 10
    for probabilities in result.policy.values():
        np.testing.assert_allclose(probabilities.sum(axis=0), 1)
