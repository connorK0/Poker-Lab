"""Score completed preflop practice decisions against equilibrium and the played ranges."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
from dataclasses import astuple, dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np

from poker_lab.bots.hand_strength import hand_class
from poker_lab.games.min_raise import (
    MAX_STACK,
    MinRaiseRanges,
    decision_values,
    min_raise_equilibrium,
)
from poker_lab.games.preflop import CLASS_INDEX, CLASSES, RANKS
from poker_lab.games.push_fold import BB, SB, hand_gains
from poker_lab.play.data import DataDir
from poker_lab.schema import ActionType, HandHistory, Street
from poker_lab.strategy.min_raise import min_raise_action, min_raise_history
from poker_lab.strategy.push_fold import OffTree, blind_pot, nash_ranges

MODEL_RANGES = "push_fold_model_ranges"
MIN_RAISE_MODEL_RANGES = "min_raise_model_ranges"
MIN_RAISE_ROLES = {"": "Open", "p": "Face shove", "r": "Face min-raise", "rs": "Face re-shove"}
MIN_RAISE_ACTIONS = {"f": "Fold", "p": "Shove", "r": "Min-raise", "s": "Re-shove", "c": "Call"}
RANK_ORDER = RANKS[::-1]
GRID = tuple(
    tuple(
        row + col + "s" if i < j else col + row + "o" if i > j else row * 2
        for j, col in enumerate(RANK_ORDER)
    )
    for i, row in enumerate(RANK_ORDER)
)


@dataclass(frozen=True)
class Score:
    role: str
    hand_class: str
    action: str
    equilibrium_bb: float | None
    model_bb: float | None


@cache
def _equilibrium_gains(stack: float) -> tuple[np.ndarray, np.ndarray]:
    return hand_gains(stack, *nash_ranges(stack))


def _logged_ranges(hand: HandHistory, key: str, rows: int) -> np.ndarray | None:
    stored = hand.metadata.get(key)
    if stored is None:
        return None
    try:
        ranges = np.asarray(json.loads(stored), dtype=float)
    except (ValueError, TypeError, OverflowError):
        return None
    if (
        ranges.shape != (rows, len(CLASSES))
        or not np.isfinite(ranges).all()
        or np.any((ranges < 0) | (ranges > 1))
    ):
        return None
    return ranges


def encode_min_raise_ranges(ranges: MinRaiseRanges) -> str:
    return json.dumps([row.tolist() for row in astuple(ranges)])


@cache
def _min_raise_values(stack: float) -> dict[str, dict[str, np.ndarray]]:
    ranges = MinRaiseRanges.from_policy(min_raise_equilibrium(stack).policy)
    return decision_values(stack, ranges)


def _cost(gain: float, aggressive: bool) -> float | None:
    if not math.isfinite(gain):
        return None
    # At equilibrium numerical roundoff alone can favor one action in a mixed class.
    return 0.0 if abs(gain) < 1e-9 else max(0.0, -gain if aggressive else gain)


def score_hand(hand: HandHistory) -> Score | None:
    """Regret in bb for the owner's action, conditional on their class and what they faced."""
    if not hand.is_complete or len(hand.seats) != 2:
        return None
    try:
        hero = hand.seat_of("you")
        pot = blind_pot(hand.table, hand.seats, hand.actions)
    except (KeyError, OffTree):
        return None
    cards = hand.hole_cards_of(hero)
    if cards is None or len(cards.cards) != 2:
        return None
    actions = pot.decisions
    if not actions or any(action.street is not Street.PREFLOP for action in actions):
        return None
    if hero == pot.small_blind and actions[0].seat == hero:
        action = actions[0]
        player, role = SB, "Push"
        aggressive = pot.is_push(action)
    elif (
        hero == pot.big_blind
        and len(actions) == 2
        and pot.is_push(actions[0])
        and actions[1].seat == hero
    ):
        action = actions[1]
        player, role = BB, "Call"
        aggressive = action.action_type is ActionType.CALL
    else:
        return None
    if not aggressive and action.action_type is not ActionType.FOLD:
        return None
    cls = hand_class(*(card.card for card in cards.cards))
    k = CLASS_INDEX[cls]
    equilibrium = _cost(float(_equilibrium_gains(pot.stack)[player][k]), aggressive)
    played = _logged_ranges(hand, MODEL_RANGES, 2)
    model = (
        _cost(float(hand_gains(pot.stack, *played)[player][k]), aggressive)
        if played is not None
        else None
    )
    return Score(role, cls, role if aggressive else "Fold", equilibrium, model)


def _action_cost(values: dict[str, np.ndarray], action: str, k: int) -> float | None:
    chosen = float(values[action][k])
    if not math.isfinite(chosen):
        return None
    loss = max(float(ev[k]) for ev in values.values()) - chosen
    return 0.0 if loss < 1e-9 else loss


def score_min_raise_hand(hand: HandHistory) -> tuple[Score, ...]:
    """Grade each owner decision separately, including the response to a re-shove."""
    if not hand.is_complete or len(hand.seats) != 2:
        return ()
    try:
        hero = hand.seat_of("you")
        pot = blind_pot(hand.table, hand.seats, hand.actions, max_stack=MAX_STACK)
        cards = hand.hole_cards_of(hero)
        if cards is None or not cards.cards:
            return ()
        spots = []
        big = hand.table.big_blind
        for i, action in enumerate(pot.decisions):
            if action.street is not Street.PREFLOP:
                return ()
            history = min_raise_history(replace(pot, decisions=pot.decisions[:i]), action.seat, big)
            key = min_raise_action(pot, history, action, big)
            if action.seat == hero:
                spots.append((history, key))
    except (KeyError, OffTree):
        return ()
    if not spots:
        return ()
    cls = hand_class(*(card.card for card in cards.cards))
    k = CLASS_INDEX[cls]
    equilibrium = _min_raise_values(pot.stack)
    stored = _logged_ranges(hand, MIN_RAISE_MODEL_RANGES, 5)
    played = (
        decision_values(pot.stack, MinRaiseRanges(*stored))
        if stored is not None and np.all(stored[0] + stored[1] <= 1 + 1e-9)
        else None
    )
    return tuple(
        Score(
            MIN_RAISE_ROLES[history],
            cls,
            MIN_RAISE_ACTIONS[key],
            _action_cost(equilibrium[history], key, k),
            _action_cost(played[history], key, k) if played is not None else None,
        )
        for history, key in spots
    )


class Costs:
    def __init__(self) -> None:
        self.hands = 0
        self.decisions = 0
        self.eq_count = 0
        self.model_count = 0
        self.eq_cost = 0.0
        self.model_cost = 0.0

    def add(self, scores: Iterable[Score]) -> None:
        self.hands += 1
        for score in scores:
            self.decisions += 1
            if score.equilibrium_bb is not None:
                self.eq_count += 1
                self.eq_cost += score.equilibrium_bb
            if score.model_bb is not None:
                self.model_count += 1
                self.model_cost += score.model_bb

    def report(self) -> dict:
        has_equilibrium = self.hands > 0 and (self.eq_count > 0 or self.decisions == 0)
        has_model_rate = self.hands > 0 and self.model_count == self.decisions
        return {
            "hands": self.hands,
            "decisions": self.decisions,
            "equilibrium_scored": self.eq_count,
            "equilibrium_bb": self.eq_cost if has_equilibrium else None,
            "equilibrium_per_100": 100 * self.eq_cost / self.hands if has_equilibrium else None,
            "model_scored": self.model_count,
            "model_bb": self.model_cost if self.model_count or has_model_rate else None,
            "model_per_100": 100 * self.model_cost / self.hands if has_model_rate else None,
        }


def coach_report(data: DataDir, mode: str = "pushfold") -> dict:
    """Score one game's completed saved hands in play order."""
    if mode == "pushfold":
        prefix, roles = "pf-", ("Push", "Call")
    elif mode == "minraise":
        prefix, roles = "mr-", tuple(MIN_RAISE_ROLES.values())
    else:
        raise ValueError("choose pushfold or minraise")
    overall, block = Costs(), Costs()
    by_class = {(role, cls): Costs() for role in roles for cls in CLASSES}
    sessions, trend, decisions = [], [], []
    for session_id in reversed(data.saved_sessions()):
        if not session_id.startswith(prefix):
            continue
        session = Costs()
        for i, hand in enumerate(data.completed_hands(session_id), 1):
            if mode == "minraise":
                scores = score_min_raise_hand(hand)
            else:
                score = score_hand(hand)
                scores = () if score is None else (score,)
            overall.add(scores)
            session.add(scores)
            block.add(scores)
            if block.hands == 100:
                trend.append({"through_hand": overall.hands, **block.report()})
                block = Costs()
            for score in scores:
                by_class[score.role, score.hand_class].add((score,))
                number = hand.metadata.get("hand_number", "")
                decisions.append(
                    {
                        "session_id": session_id,
                        "number": int(number) + 1 if number.isdecimal() else i,
                        "role": score.role,
                        "class": score.hand_class,
                        "action": score.action,
                        "equilibrium_bb": score.equilibrium_bb,
                        "model_bb": score.model_bb,
                    }
                )
        if session.hands:
            sessions.append({"session_id": session_id, **session.report()})
    if block.hands:
        trend.append({"through_hand": overall.hands, **block.report()})

    def class_row(role: str, cls: str) -> dict:
        costs = by_class[role, cls]
        return {
            "class": cls,
            "decisions": costs.decisions,
            "equilibrium_bb": costs.eq_cost if costs.eq_count else None,
            "model_bb": costs.model_cost if costs.model_count else None,
        }

    grids, leaks = {}, {}
    for role in roles:
        grids[role] = [[class_row(role, cls) for cls in row] for row in GRID]
        ranked = sorted(
            (entry for row in grids[role] for entry in row if entry["equilibrium_bb"]),
            key=lambda entry: (-entry["equilibrium_bb"], entry["class"]),
        )
        leaks[role] = ranked[:10]
    return {
        **overall.report(),
        "sessions": sessions,
        "trend": trend,
        "grids": grids,
        "leaks": leaks,
        "rows": decisions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Overrides POKER_LAB_PLAY_DIR")
    parser.add_argument("--mode", choices=("pushfold", "minraise"), default="pushfold")
    parser.add_argument("--json", action="store_true", help="Include the per-decision rows as JSON")
    args = parser.parse_args()
    report = coach_report(DataDir(args.data_dir), args.mode)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return

    def cost(value: float | None) -> str:
        return "—" if value is None else f"{value:.3f}"

    def summary(label: str, row: dict) -> None:
        print(
            f"{label:<28} {row['hands']:>5} {row['decisions']:>9}"
            f" {cost(row['equilibrium_bb']):>10} {cost(row['model_bb']):>10}"
            f" {cost(row['equilibrium_per_100']):>11} {cost(row['model_per_100']):>11}"
            f" {row['model_scored']:>12}"
        )

    print("Costs are in bb. A dash indicates unavailable data.")
    print("The played column is based on decisions with a recorded model range.")
    print(
        f"{'Sample':<28} {'Hands':>5} {'Decisions':>9} {'Eq.':>10} {'Played':>10}"
        f" {'Eq./100':>11} {'Played/100':>11} {'Played count':>12}"
    )
    summary("All saved hands", report)
    for row in report["sessions"]:
        summary(row["session_id"], row)
    print("\nConsecutive blocks of up to 100 hands")
    for row in report["trend"]:
        summary(f"Through hand {row['through_hand']}", row)
    for role, grid in report["grids"].items():
        print(f"\n{role}: costliest classes against equilibrium (equilibrium / played)")
        for row in report["leaks"][role]:
            print(f"{row['class']:4} {cost(row['equilibrium_bb'])} / {cost(row['model_bb'])}")
        print(f"Equilibrium cost grid for {role.lower()} decisions")
        print(" ".join(f"{rank:>7}" for rank in RANK_ORDER))
        for row in grid:
            print(" ".join(f"{cost(entry['equilibrium_bb']):>7}" for entry in row))


if __name__ == "__main__":
    main()
