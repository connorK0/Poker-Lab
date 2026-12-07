"""Registered river solver benchmark on synthetic ranges.

Use seed 2026 once from the clean registration commit. The starting pot is
one and every payoff and exploitability is expressed as a fraction of that pot.
Use the same CFR+ run at 30, 100, 300, 1,000 and 3,000 iterations. The 300 and
3,000 budgets match the practice page's default and maximum.

The two controls are a pot-sized polarized bet against a bluff catcher and
a royal-flush board where both seats play the board. The three other boards
cover unpaired, paired and flush textures at stack-to-pot ratios 0.5, 1.8
and 4, respectively. Randomize suits and draw eight unique weighted combos
per seat for the small cases. For the full cases, keep all legal combos with
positive weights, tilt opposite seats toward stronger and weaker ranks,
respectively, and multiply the weights by independent draws from U(0.75, 1.25).
These are synthetic positions without assumptions about earlier street play.
Use the enumerated sequence-form LP for the controls and small cases, and the
exact fixed-policy best-response residual for all cases.

Predictions chosen on development seeds 98 and 99:

P1. At 300 iterations the polarized bet's bluff share and the caller's
defense frequency are within 0.001 of one third and one half, respectively.
On the forced-split board the value is within 0.0001 of half the pot and
exploitability is below 0.0001 of the pot.
P2. At 3,000 iterations each of the three random small cases has an LP value
gap and an exploitability below 0.001 of the pot.
P3. At 300 iterations every full-range case has exploitability below 0.003
of the pot.
P4. At 3,000 iterations every full-range case has exploitability below 0.0003
of the pot and below one fifth of its exploitability at 300 iterations.
"""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from experiments.common import REPO_ROOT, run_metadata, save_json
from poker_lab.exploit.lbr.equity import COMBOS, blocked_mask
from poker_lab.games.base import CHANCE, Game
from poker_lab.games.river import RiverAction, RiverDeal, RiverNode, parse_range, river_tree
from poker_lab.games.tree import compile_tree
from poker_lab.schema.cards import card_to_id, parse_cards
from poker_lab.solvers.lp import solve_lp
from poker_lab.solvers.river import RiverSolver

POT = 1.0
BUDGETS = (30, 100, 300, 1000, 3000)
POLAR_BOARD = "2c 3d 7h 8s Tc"
TEXTURES = (
    ("unpaired", "2c 5d 8h Js Qc", 0.5),
    ("paired", "3c 3d 7h Ts Qc", 1.8),
    ("flush", "3c 5c 8d Jc Qs", 4.0),
)


class EnumeratedRiver(Game):
    """Expand legal private deals for an LP reference on small ranges."""

    def __init__(self, root: RiverNode, deal: RiverDeal) -> None:
        self.root = root
        self.deal = deal
        w0, w1 = deal.weights
        legal = [
            (int(i), int(j))
            for i, j in product(np.flatnonzero(w0), np.flatnonzero(w1))
            if set(deal.cards[:, i]).isdisjoint(deal.cards[:, j])
        ]
        mass = sum(w0[i] * w1[j] for i, j in legal)
        self.outcomes = tuple((f"{i},{j}", w0[i] * w1[j] / mass) for i, j in legal)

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


@dataclass(frozen=True)
class Case:
    name: str
    group: str
    board: tuple[str, ...]
    stack: float
    deal: RiverDeal
    root: RiverNode


def cases(seed: int) -> list[Case]:
    board = parse_cards(POLAR_BOARD)
    bet = RiverNode(
        ("Bet",),
        1,
        (
            RiverAction("Fold", RiverNode(("Bet", "Fold"), payoff=0.5)),
            RiverAction("Call", RiverNode(("Bet", "Call"), payoff=1.5, showdown=True)),
        ),
    )
    polar = RiverNode(
        (),
        0,
        (
            RiverAction("Check", RiverNode(("Check",), payoff=0.5, showdown=True)),
            RiverAction("Bet", bet, POT),
        ),
    )
    result = [
        Case(
            "polarized",
            "control",
            board,
            POT,
            RiverDeal.from_ranges(board, parse_range("AsAd,5c4c"), parse_range("9d9s")),
            polar,
        ),
    ]
    tie = parse_cards("As Ks Qs Js Ts")
    symmetric = parse_range("AA,KK,72o")
    result.append(
        Case(
            "board-plays",
            "control",
            tie,
            POT / 2,
            RiverDeal.from_ranges(tie, symmetric, symmetric),
            river_tree(POT, POT / 2),
        )
    )
    rng = np.random.default_rng(seed)
    for name, text, stack in TEXTURES:
        suits = dict(zip("cdhs", rng.permutation(list("cdhs")), strict=True))
        board = parse_cards(" ".join(card[0] + suits[card[1]] for card in text.split()))
        legal = np.flatnonzero(~blocked_mask([card_to_id(card) for card in board]))
        indices = rng.choice(legal, size=(2, 8), replace=False)
        sparse = np.zeros((2, len(COMBOS)))
        sparse[np.arange(2)[:, None], indices] = rng.uniform(0.5, 2, (2, 8))
        root = river_tree(POT, stack)
        result.append(
            Case(
                f"{name}-small", "small", board, stack, RiverDeal.from_ranges(board, *sparse), root
            )
        )
        full = np.ones(len(COMBOS))
        uniform = RiverDeal.from_ranges(board, full, full)
        strength = 1 - uniform.ranks / (uniform.rank_count - 1)
        dense = np.ones_like(sparse)
        weights = rng.uniform(0.75, 1.25, (2, len(legal)))
        dense[0, legal] = weights[0] * (1 + 3 * strength**2)
        dense[1, legal] = weights[1] * (1 + 3 * (1 - strength) ** 2)
        result.append(
            Case(f"{name}-full", "full", board, stack, RiverDeal.from_ranges(board, *dense), root)
        )
    return result


def measure(case: Case, budgets: tuple[int, ...]) -> dict:
    solver = RiverSolver(case.root, case.deal)
    lp_value = None
    if case.group != "full":
        tree = compile_tree(EnumeratedRiver(case.root, case.deal))
        lp_value = float(solve_lp(tree).value) + POT / 2
    points = []
    for n in budgets:
        solver.iterate(n - solver.iterations)
        solution = solver.solution(POT)
        row = {
            "iterations": n,
            "oop_value": solution.value,
            "exploitability": solution.exploitability,
        }
        if lp_value is not None:
            row["lp_value_gap"] = abs(solution.value - lp_value)
        if case.name == "polarized":
            w0, w1 = case.deal.weights
            bet_mass = solution.policy[()][1] * w0
            bluff = np.argmax(np.where(w0 > 0, case.deal.ranks, -1))
            caller = np.flatnonzero(w1)[0]
            row["bluff_share"] = float(bet_mass[bluff] / bet_mass.sum())
            row["call_frequency"] = float(solution.policy[("Bet",)][1, caller])
        points.append(row)
    return {
        "name": case.name,
        "group": case.group,
        "board": case.board,
        "stack": case.stack,
        "range_sizes": [int(np.count_nonzero(w)) for w in case.deal.weights],
        "lp_value": lp_value,
        "points": points,
    }


def predictions(rows: list[dict]) -> dict[str, bool]:
    by_name = {row["name"]: {point["iterations"]: point for point in row["points"]} for row in rows}
    polar = by_name["polarized"][300]
    tie = by_name["board-plays"][300]
    small = [by_name[row["name"]][3000] for row in rows if row["group"] == "small"]
    full = [by_name[row["name"]] for row in rows if row["group"] == "full"]
    return {
        "P1": abs(polar["bluff_share"] - 1 / 3) <= 0.001
        and abs(polar["call_frequency"] - 0.5) <= 0.001
        and abs(tie["oop_value"] - 0.5) <= 0.0001
        and tie["exploitability"] < 0.0001,
        "P2": all(p["lp_value_gap"] < 0.001 and p["exploitability"] < 0.001 for p in small),
        "P3": all(p[300]["exploitability"] < 0.003 for p in full),
        "P4": all(
            p[3000]["exploitability"] < min(0.0003, p[300]["exploitability"] / 5) for p in full
        ),
    }


def run(seed: int, output: Path, budgets: tuple[int, ...] = BUDGETS) -> None:
    if output.exists():
        raise ValueError(f"choose a fresh output file, {output} already exists")
    metadata = run_metadata(seed, {"pot": POT, "budgets": budgets})
    if seed == 2026:
        if budgets != BUDGETS:
            raise ValueError("seed 2026 requires the registered iteration budgets")
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=REPO_ROOT
        )
        if status or metadata["git"]["dirty"] is not False:
            raise ValueError("seed 2026 requires a clean checkout of the registration")
    rows = []
    for case in cases(seed):
        print(case.name, flush=True)
        rows.append(measure(case, budgets))
    report = {"meta": metadata, "cases": rows}
    if budgets == BUDGETS:
        report["predictions"] = predictions(rows)
    save_json(report, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(98, 99, 2026), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    args = parser.parse_args()
    budgets = tuple(args.budgets)
    if budgets[0] <= 0 or tuple(sorted(set(budgets))) != budgets:
        parser.error("iteration budgets must be positive and strictly increasing")
    try:
        run(args.seed, args.out, budgets)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
