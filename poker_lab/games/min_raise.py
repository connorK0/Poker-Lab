"""Heads-up preflop with a small-blind min-raise and a big-blind re-shove.

Every line resolves before the flop through a fold or a matched all-in. In big blinds,
the small blind pays 0.5 to open-fold, gains 1 when the big blind folds, and pays 2
when it min-raises and folds to a shove. Both called shoves use the same P3.1 class
matchups and card removal. The LP is exact for the supplied equity table.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache

import numpy as np

from poker_lab.games.policy import TabularPolicy
from poker_lab.games.preflop import CLASS_INDEX, CLASSES, Matchups, load_matchups
from poker_lab.games.push_fold import SB, PushFoldGame, PushFoldState
from poker_lab.games.tree import TERMINAL, GameTree, compile_tree
from poker_lab.solvers.lp import LPSolution, solve_lp

MIN_STACK, MAX_STACK = 10, 30
_MIN_RAISE_ACTIONS = {
    "": ("f", "p", "r"),
    "p": ("f", "c"),
    "r": ("f", "s"),
    "rs": ("f", "c"),
}
_FOLD_PAYOFFS = {"f": -0.5, "pf": 1.0, "rf": 1.0, "rsf": -2.0}


class MinRaiseGame(PushFoldGame):
    name = "min_raise"

    def __init__(
        self, stack: float, matchups: Matchups | None = None, *, allow_min_raise: bool = True
    ) -> None:
        if not MIN_STACK <= stack <= MAX_STACK:
            raise ValueError(f"stack must be {MIN_STACK}–{MAX_STACK} bb")
        super().__init__(stack, matchups)
        self.allow_min_raise = allow_min_raise

    def is_terminal(self, state: PushFoldState) -> bool:
        return state.history not in _MIN_RAISE_ACTIONS

    def current_player(self, state: PushFoldState) -> int:
        if state.history == "rs":
            return SB
        return super().current_player(state)

    def legal_actions(self, state: PushFoldState) -> tuple[str, ...]:
        if not self.allow_min_raise:
            return super().legal_actions(state)
        return _MIN_RAISE_ACTIONS[state.history]

    def utility(self, state: PushFoldState) -> float:
        if state.history in _FOLD_PAYOFFS:
            return _FOLD_PAYOFFS[state.history]
        return super().utility(state)

    def information_set(self, state: PushFoldState) -> str:
        sb, bb = state.deal
        actor = self.current_player(state)
        return f"{CLASSES[sb if actor == SB else bb]}|{state.history}"


@cache
def _base_tree(matchups: Matchups) -> tuple[GameTree, np.ndarray]:
    tree = compile_tree(MinRaiseGame(MIN_STACK, matchups))
    called = (tree.player == TERMINAL) & np.array([label == "c" for label in tree.labels])
    return tree, called


def min_raise_tree(stack: float, matchups: Matchups | None = None) -> GameTree:
    if not MIN_STACK <= stack <= MAX_STACK:
        raise ValueError(f"stack must be {MIN_STACK}–{MAX_STACK} bb")
    base, called = _base_tree(matchups or load_matchups())
    utility = base.utility.copy()
    utility[called] *= stack / MIN_STACK
    return replace(base, game_name=f"min_raise_{stack:g}bb", utility=utility)


@cache
def min_raise_equilibrium(stack: float) -> LPSolution:
    return solve_lp(min_raise_tree(stack))


def push_fold_in_larger_game(tree: GameTree, push: np.ndarray, call: np.ndarray) -> TabularPolicy:
    """Use the push/fold call range to re-shove against a min-raise.

    Push/fold has no prescribed response at that node. This extension holds the
    existing call probabilities fixed for the comparison. The small blind always
    folds after min-raising because the baseline never actually opens to 2 bb.
    """

    def weights(key: str, _actions: tuple[str, ...]) -> dict[str, float]:
        cls, _, history = key.partition("|")
        i = CLASS_INDEX[cls]
        if history == "":
            return {"f": 1 - push[i], "p": push[i]}
        if history == "p":
            return {"f": 1 - call[i], "c": call[i]}
        if history == "r":
            return {"f": 1 - call[i], "s": call[i]}
        return {"f": 1.0}

    return TabularPolicy.from_function(tree, weights)


@dataclass(frozen=True, slots=True)
class MinRaiseRanges:
    """Aggressive-action probabilities indexed by starting-hand class."""

    open_shove: np.ndarray
    open_raise: np.ndarray
    call_open_shove: np.ndarray
    reshove: np.ndarray
    call_reshove: np.ndarray

    @classmethod
    def from_policy(cls, policy: TabularPolicy) -> MinRaiseRanges:
        def row(history: str, action: str) -> np.ndarray:
            return np.array(
                [
                    policy.action_probabilities(key)[action]
                    if (key := f"{hand}|{history}") in policy.tree.infoset_index
                    else 0.0
                    for hand in CLASSES
                ]
            )

        return cls(row("", "p"), row("", "r"), row("p", "c"), row("r", "s"), row("rs", "c"))


def _conditional(total: np.ndarray, mass: np.ndarray) -> np.ndarray:
    return np.divide(total, mass, out=np.full_like(total, np.nan), where=mass > 0)


def _action_values(
    stack: float, ranges: MinRaiseRanges, matchups: Matchups
) -> tuple[dict[str, dict[str, np.ndarray]], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    deal = matchups.deal_prob
    showdown = stack * (2 * matchups.equity - 1)
    opening_mass = deal.sum(axis=1)

    # The small blind can still choose the better response at the later call decision.
    reshove_mass = deal * ranges.reshove[None, :]
    faced_reshove = reshove_mass.sum(axis=1)
    call_total = (reshove_mass * showdown).sum(axis=1)
    raise_total = opening_mass - faced_reshove + np.maximum(call_total, -2 * faced_reshove)
    shove_total = (deal * (1 + ranges.call_open_shove[None, :] * (showdown - 1))).sum(axis=1)

    faced_shove = deal * ranges.open_shove[:, None]
    faced_raise = deal * ranges.open_raise[:, None]
    bb_shove_mass = faced_shove.sum(axis=0)
    bb_raise_mass = faced_raise.sum(axis=0)
    sb_after_reshove = -2 + ranges.call_reshove[:, None] * (showdown + 2)

    def fold(value: float, mass: np.ndarray) -> np.ndarray:
        return np.where(mass > 0, value, np.nan)

    values = {
        "": {
            "f": fold(-0.5, opening_mass),
            "p": _conditional(shove_total, opening_mass),
            "r": _conditional(raise_total, opening_mass),
        },
        "p": {
            "f": fold(-1, bb_shove_mass),
            "c": _conditional(-(faced_shove * showdown).sum(axis=0), bb_shove_mass),
        },
        "r": {
            "f": fold(-1, bb_raise_mass),
            "s": _conditional(-(faced_raise * sb_after_reshove).sum(axis=0), bb_raise_mass),
        },
        "rs": {
            "f": fold(-2, faced_reshove),
            "c": _conditional(call_total, faced_reshove),
        },
    }
    return values, (opening_mass, bb_shove_mass, bb_raise_mass)


def decision_values(
    stack: float, ranges: MinRaiseRanges, matchups: Matchups | None = None
) -> dict[str, dict[str, np.ndarray]]:
    """EV in bb by public history, hero action, and hero class against fixed opponent ranges.

    Opening raise EV assumes the hero makes its best later call or fold against the
    re-shove range. The later decision can be scored separately. At a history with
    zero opponent reach for the held class, the conditional values are NaN.
    """
    values, _ = _action_values(stack, ranges, matchups or load_matchups())
    return values


def closed_form_best_responses(
    stack: float, policy: TabularPolicy, matchups: Matchups | None = None
) -> tuple[float, float]:
    """Integrate best actions over the deck to cross-check tree best responses."""
    ranges = MinRaiseRanges.from_policy(policy)
    values, masses = _action_values(stack, ranges, matchups or load_matchups())
    responses = []
    for history, mass in zip(("", "p", "r"), masses, strict=True):
        reachable = mass > 0
        best = np.maximum.reduce(list(values[history].values()))
        responses.append(float(best[reachable] @ mass[reachable]))
    open_fold = 0.5 * (masses[0] @ (1 - ranges.open_shove - ranges.open_raise))
    return responses[0], float(open_fold + responses[1] + responses[2])
