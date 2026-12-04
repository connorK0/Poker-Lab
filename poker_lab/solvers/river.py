"""Vectorized CFR+ over river combos, keeping only the public betting tree.

Each information set is a public node and one of the acting player's combos.
At a terminal, the opponent's reach weights are summed with exact blockers and
river hand ranks. This factors the chance deal without creating one subtree for
every pair of private hands. Regret updates alternate by player and the average
strategy weights iteration t's contribution by t, as in tabular CFR+.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from poker_lab.games.river import RiverDeal, RiverNode

History = tuple[str, ...]
Strategy = dict[History, np.ndarray]


@dataclass(frozen=True, slots=True)
class RiverSolution:
    value: float  # P0's share of the original pot, net of subsequent betting
    exploitability: float  # half the two best-response gains, in the pot's units
    policy: Strategy  # action x combo, in tree and RiverDeal order
    action_values: Strategy  # EV before choosing each action, conditional on the combo
    combo_values: tuple[np.ndarray, np.ndarray]


def _normalize(values: np.ndarray) -> np.ndarray:
    mass = values.sum(axis=0)
    return np.divide(values, mass, out=np.full_like(values, 1 / len(values)), where=mass > 0)


def _condition(values: np.ndarray, mass: np.ndarray) -> np.ndarray:
    return np.divide(values, mass, out=np.full_like(values, np.nan), where=mass > 0)


def decision_nodes(root: RiverNode) -> tuple[RiverNode, ...]:
    """Decision nodes in betting order, including branches with zero policy reach."""
    if root.actor is None:
        return ()
    return (root, *(node for action in root.actions for node in decision_nodes(action.child)))


class RiverSolver:
    def __init__(self, root: RiverNode, deal: RiverDeal) -> None:
        self.root, self.deal = root, deal
        self.nodes = decision_nodes(root)
        n = len(deal.combos)
        self._regret = {node.history: np.zeros((len(node.actions), n)) for node in self.nodes}
        self._average = {key: np.zeros_like(row) for key, row in self._regret.items()}
        self.iterations = 0

    def _walk(
        self,
        node: RiverNode,
        hero: int,
        own: np.ndarray,
        opp: np.ndarray,
        policy: Strategy,
        *,
        update: bool = False,
        best: bool = False,
        values: Strategy | None = None,
    ) -> np.ndarray:
        if node.actor is None:
            if node.showdown:
                return node.payoff * self.deal.showdown_mass(opp)
            return (node.payoff if hero == 0 else -node.payoff) * self.deal.compatible_mass(opp)
        key = node.history
        probs = policy[key]
        if node.actor != hero:
            return sum(
                self._walk(
                    action.child,
                    hero,
                    own,
                    opp * p,
                    policy,
                    update=update,
                    best=best,
                    values=values,
                )
                for action, p in zip(node.actions, probs, strict=True)
            )
        children = np.array(
            [
                self._walk(
                    action.child,
                    hero,
                    own * p,
                    opp,
                    policy,
                    update=update,
                    best=best,
                    values=values,
                )
                for action, p in zip(node.actions, probs, strict=True)
            ]
        )
        if best:
            return children.max(axis=0)
        average = (probs * children).sum(axis=0)
        if update:
            self._regret[key] = np.maximum(0, self._regret[key] + children - average)
            self._average[key] += (self.iterations * own) * probs
        if values is not None:
            values[key] = _condition(children, self.deal.compatible_mass(opp))
        return average

    def iterate(self, n: int) -> None:
        if type(n) is not int or n <= 0:
            raise ValueError("iterations must be a positive integer")
        for _ in range(n):
            self.iterations += 1
            for hero in (0, 1):
                profile = {key: _normalize(row) for key, row in self._regret.items()}
                self._walk(
                    self.root,
                    hero,
                    np.ones_like(self.deal.weights[hero]),
                    self.deal.weights[1 - hero],
                    profile,
                    update=True,
                )

    def solution(self, pot: float) -> RiverSolution:
        half = pot / 2
        profile = {key: _normalize(row) for key, row in self._average.items()}
        values: Strategy = {}
        expected, best, conditional = [], [], []
        joint = self.deal.joint_mass()
        for hero in (0, 1):
            own, opp = self.deal.weights[hero], self.deal.weights[1 - hero]
            vector = self._walk(self.root, hero, own, opp, profile, values=values)
            expected.append(float(own @ vector) / joint)
            optimum = self._walk(self.root, hero, own, opp, profile, best=True)
            best.append(float(own @ optimum) / joint)
            conditional.append(_condition(vector, self.deal.compatible_mass(opp)) + half)
        return RiverSolution(
            expected[0] + half,
            max(0.0, (best[0] + best[1]) / 2),
            profile,
            {key: row + half for key, row in values.items()},
            (conditional[0], conditional[1]),
        )
