"""Solve a local river spot from a board, two weighted ranges, a pot, and stacks."""

from __future__ import annotations

import argparse
import json
import math

from poker_lab.exploit.lbr.equity import combo_cards, combo_class_index
from poker_lab.games.preflop import CLASSES
from poker_lab.games.river import RiverDeal, parse_range, river_tree
from poker_lab.schema.cards import parse_cards
from poker_lab.solvers.river import RiverSolver

DEFAULT_ITERATIONS = 300
MAX_ITERATIONS = 3000


def _amount(raw: object, name: str) -> float:
    if type(raw) not in (int, float):
        raise ValueError(f"{name} must be a nonnegative number")
    try:
        amount = float(raw)
    except OverflowError:
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(amount) or amount < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return amount


def _ev(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def solve_spot(body: object) -> dict:
    fields = {"board", "oop", "ip", "pot", "oop_stack", "ip_stack", "iterations"}
    if not isinstance(body, dict) or set(body) != fields:
        raise ValueError("enter a board, both ranges and stacks, a pot, and an iteration count")
    if any(not isinstance(body[key], str) for key in ("board", "oop", "ip")):
        raise ValueError("the board and ranges must be text")
    board = parse_cards(body["board"])
    pot = _amount(body["pot"], "pot")
    stacks = (_amount(body["oop_stack"], "first stack"), _amount(body["ip_stack"], "second stack"))
    iterations = body["iterations"]
    if type(iterations) is not int or not 1 <= iterations <= MAX_ITERATIONS:
        raise ValueError(f"iterations must be an integer from 1 to {MAX_ITERATIONS}")
    deal = RiverDeal.from_ranges(board, parse_range(body["oop"]), parse_range(body["ip"]))
    root = river_tree(pot, min(stacks))
    solver = RiverSolver(root, deal)
    solver.iterate(iterations)
    solution = solver.solution(pot)
    combos = [
        {
            "cards": combo_cards(k),
            "class": CLASSES[combo_class_index()[k]],
            "weight": [float(weights[i]) for weights in deal.weights],
            "ev": [_ev(values[i]) for values in solution.combo_values],
        }
        for i, k in enumerate(deal.combos)
    ]
    decisions = []
    for node in solver.nodes:
        assert node.actor is not None
        probs, values = solution.policy[node.history], solution.action_values[node.history]
        decisions.append(
            {
                "history": node.history,
                "actor": node.actor,
                "actions": [{"label": move.label, "amount": move.amount} for move in node.actions],
                "combos": [
                    {
                        "combo": i,
                        "probabilities": probs[:, i].tolist(),
                        "ev": [_ev(value) for value in values[:, i]],
                    }
                    for i, weight in enumerate(deal.weights[node.actor])
                    if weight > 0
                ],
            }
        )
    return {
        "board": board,
        "iterations": iterations,
        "pot": pot,
        "effective_stack": min(stacks),
        "oop_value": solution.value,
        "ip_value": pot - solution.value,
        "exploitability": solution.exploitability,
        "combos": combos,
        "decisions": decisions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", required=True, help='Five cards, for example "2c 3d 7h 8s Tc"')
    parser.add_argument("--oop", required=True, help='First player range, e.g. "AA,AKs:0.5"')
    parser.add_argument("--ip", required=True, help='Second player range, e.g. "99,AsKh:0.5"')
    parser.add_argument("--pot", type=float, required=True)
    parser.add_argument("--oop-stack", type=float, required=True)
    parser.add_argument("--ip-stack", type=float, required=True)
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    args = parser.parse_args()
    try:
        report = solve_spot(vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
