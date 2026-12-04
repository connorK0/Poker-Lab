"""Use the exact restricted preflop strategy at its matching heads-up decisions."""

from __future__ import annotations

import numpy as np

from poker_lab.bots.hand_strength import hand_class
from poker_lab.engine.agent import Decision
from poker_lab.games.min_raise import MAX_STACK, MIN_STACK, min_raise_equilibrium
from poker_lab.games.preflop import CLASSES
from poker_lab.schema import Action, ActionType, LegalActions, PublicHandState, SeatView, Street
from poker_lab.strategy.base import ActionDistribution, StrategyProvider, require_actor
from poker_lab.strategy.push_fold import BlindPot, OffTree, blind_pot


def min_raise_history(pot: BlindPot, seat: int, big_blind: int) -> str:
    """Identify the restricted-game information set from public betting."""
    if pot.stack < MIN_STACK:
        raise OffTree(f"the restricted game starts at {MIN_STACK} bb")
    sb, bb, actions = pot.small_blind, pot.big_blind, pot.decisions
    if not actions and seat == sb:
        return ""
    if len(actions) == 1 and seat == bb and pot.is_push(actions[0]):
        return "p"
    if (
        actions
        and actions[0].seat == sb
        and actions[0].action_type is ActionType.RAISE
        and actions[0].total_bet == 2 * big_blind
    ):
        if len(actions) == 1 and seat == bb:
            return "r"
        if (
            len(actions) == 2
            and seat == sb
            and actions[1].seat == bb
            and actions[1].action_type is ActionType.RAISE
            and actions[1].total_bet >= pot.effective
        ):
            return "rs"
    raise OffTree("the previous actions are outside the restricted game")


def min_raise_spot(public: PublicHandState, seat: int) -> tuple[float, str]:
    """Return the effective stack and public betting history of a covered decision."""
    if len(public.seats) != 2 or public.street is not Street.PREFLOP:
        raise OffTree("the restricted game is heads-up and preflop")
    pot = blind_pot(public.table, public.seats, public.actions, max_stack=MAX_STACK)
    return pot.stack, min_raise_history(pot, seat, public.table.big_blind)


def min_raise_action(pot: BlindPot, history: str, action: Action, big_blind: int) -> str:
    """Map a saved action at a checked information set onto the restricted game."""
    if action.action_type is ActionType.FOLD:
        return "f"
    if history in ("p", "rs") and action.action_type is ActionType.CALL:
        return "c"
    if action.action_type is ActionType.RAISE:
        if history == "":
            if action.total_bet == 2 * big_blind:
                return "r"
            if pot.is_push(action):
                return "p"
        elif history == "r" and action.total_bet >= pot.effective:
            return "s"
    raise OffTree("the decision is outside the restricted game")


def min_raise_menu(spot: str, legal: LegalActions) -> dict[str, Decision]:
    menu = {"f": Decision.fold()}
    if spot in ("p", "rs") and legal.can_fold and not legal.can_check:
        return menu | {"c": Decision.check_call()}
    if spot in ("", "r") and legal.can_bet_or_raise:
        shove = Decision.bet_raise(legal.max_raise_to)
        if spot == "r":
            return menu | {"s": shove}
        if legal.min_raise_to < legal.max_raise_to:
            return menu | {"p": shove, "r": Decision.bet_raise(legal.min_raise_to)}
    raise OffTree("the action menu cannot represent the restricted game")


class MinRaiseStrategy(StrategyProvider):
    name = "min_raise_nash"

    def __init__(self, fallback: StrategyProvider | None = None) -> None:
        self.fallback = fallback

    def action_distribution(self, view: SeatView) -> ActionDistribution:
        legal = require_actor(view)
        try:
            stack, spot = min_raise_spot(view.public, view.seat)
            menu = min_raise_menu(spot, legal)
        except OffTree:
            if self.fallback is None:
                raise
            return self.fallback.action_distribution(view)
        key = f"{hand_class(*view.hole_cards)}|{spot}"
        policy = min_raise_equilibrium(stack).policy.action_probabilities(key)
        weights = {menu[action]: prob for action, prob in policy.items()}
        return ActionDistribution.from_weights(weights)

    def class_probabilities(self, stack: float, history: str) -> dict[str, np.ndarray]:
        policy = min_raise_equilibrium(stack).policy
        rows = [policy.action_probabilities(f"{cls}|{history}") for cls in CLASSES]
        return {action: np.array([row[action] for row in rows]) for action in rows[0]}
