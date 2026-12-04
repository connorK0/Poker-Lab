"""One river betting round with exact showdowns and card removal."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from poker_lab.engine.fast_hand import phe_rank
from poker_lab.exploit.lbr.equity import COMBOS, blocked_mask, combo_class_index, combo_index
from poker_lab.games.preflop import CLASS_INDEX, N_COMBOS
from poker_lab.schema.cards import card_to_id, parse_cards


def parse_range(text: str) -> np.ndarray:
    """Return 1,326 per-combo weights. Accept AA, AKs:0.5, AsKh:2 and *."""
    weights = np.zeros(N_COMBOS)
    seen = np.zeros(N_COMBOS, dtype=bool)
    for token in re.split(r"[\s,]+", text.strip()):
        if not token:
            continue
        name, colon, amount = token.partition(":")
        try:
            weight = float(amount) if colon else 1.0
        except ValueError:
            raise ValueError(f"invalid weight in {token!r}") from None
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"weight in {token!r} must be finite and nonnegative")
        cls = name[:2].upper() + name[2:].lower()
        if name == "*":
            indices = slice(None)
        elif cls in CLASS_INDEX:
            indices = combo_class_index() == CLASS_INDEX[cls]
        else:
            cards = parse_cards(name)
            if len(cards) != 2 or cards[0] == cards[1]:
                raise ValueError(f"expected a hand class or two distinct cards in {token!r}")
            indices = combo_index(*(card_to_id(card) for card in cards))
        if np.any(seen[indices]):
            raise ValueError(f"the range lists a combo twice at {token!r}")
        seen[indices] = True
        weights[indices] = weight
    if not np.any(weights):
        raise ValueError("each range needs a positive weight")
    return weights


@dataclass(frozen=True, slots=True)
class RiverAction:
    label: str
    child: RiverNode
    amount: float | None = None  # total contribution on the river after betting or raising


@dataclass(frozen=True, slots=True)
class RiverNode:
    history: tuple[str, ...]
    actor: int | None = None
    actions: tuple[RiverAction, ...] = ()
    payoff: float = 0.0  # fixed centered payoff to P0, or the showdown stake
    showdown: bool = False


def river_tree(pot: float, effective: float) -> RiverNode:
    """Check, half pot, pot or all-in, then at most one pot-sized raise."""
    if not (math.isfinite(pot + 2 * effective) and pot > 0 and effective >= 0):
        raise ValueError("the pot must be positive and the effective stack nonnegative")
    half = pot / 2

    def spot(
        history: tuple[str, ...], actor: int, own: float, other: float, raised: bool = False
    ) -> RiverNode:
        actions = []
        if own == other:
            next_history = (*history, "Check")
            after = (
                RiverNode(next_history, payoff=half + own, showdown=True)
                if history or effective == 0
                else spot(next_history, 1 - actor, other, own)
            )
            actions.append(RiverAction("Check", after))
            used = {0.0}
            for label, size in (("Half pot", half), ("Pot", pot), ("All-in", effective)):
                amount = min(effective, size)
                if amount not in used:
                    used.add(amount)
                    name = "All-in" if amount == effective else label
                    after = spot((*history, name), 1 - actor, other, amount)
                    actions.append(RiverAction(name, after, amount))
        else:
            fold = (half + own) * (-1 if actor == 0 else 1)
            actions.extend(
                (
                    RiverAction("Fold", RiverNode((*history, "Fold"), payoff=fold)),
                    RiverAction(
                        "Call", RiverNode((*history, "Call"), payoff=half + other, showdown=True)
                    ),
                )
            )
            # After the call, the pot contains the starting pot plus two matching bets.
            amount = min(effective, other + (pot + 2 * other))
            if not raised and amount > other:
                name = "Raise all-in" if amount == effective else "Raise pot"
                after = spot((*history, name), 1 - actor, other, amount, raised=True)
                actions.append(RiverAction(name, after, amount))
        return RiverNode(history, actor, tuple(actions))

    return spot((), 0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class RiverDeal:
    """Joint mass is proportional to the range weights, excluding blocked pairs."""

    combos: np.ndarray  # supported indices in the standard 1,326-combo order
    weights: tuple[np.ndarray, np.ndarray]
    cards: np.ndarray  # (2, supported combos)
    ranks: np.ndarray  # compressed best-hand ranks, lower is stronger
    rank_count: int

    @classmethod
    def from_ranges(
        cls, board: tuple[str, ...], first: np.ndarray, second: np.ndarray
    ) -> RiverDeal:
        if len(board) != 5 or len(set(board)) != 5:
            raise ValueError("enter five distinct board cards")
        board_ids = [card_to_id(card) for card in board]
        blocked = blocked_mask(board_ids)
        ranges = []
        for weights in (first, second):
            weights = np.asarray(weights, dtype=float)
            if (
                weights.shape != (N_COMBOS,)
                or not np.isfinite(weights).all()
                or np.any(weights < 0)
            ):
                raise ValueError("each range needs 1,326 finite, nonnegative combo weights")
            weights = weights.copy()
            weights[blocked] = 0
            maximum = weights.max()
            if maximum == 0:
                raise ValueError("each range needs a positive weight after board blockers")
            weights /= maximum
            ranges.append(weights / weights.sum())
        combos = np.flatnonzero((ranges[0] > 0) | (ranges[1] > 0))
        cards = COMBOS[combos].astype(np.int32)
        strength = [phe_rank([*board_ids, int(a), int(b)]) for a, b in cards]
        unique, ranks = np.unique(strength, return_inverse=True)
        deal = cls(combos, (ranges[0][combos], ranges[1][combos]), cards.T, ranks, len(unique))
        compatible = deal.compatible_mass((deal.weights[1] > 0).astype(float))
        if not np.any((deal.weights[0] > 0) & (compatible > 0)):
            raise ValueError("the two ranges contain no compatible deal")
        if deal.joint_mass() == 0:
            raise ValueError("the compatible deal weights are too small to represent together")
        return deal

    def _restore_small_masses(
        self, weights: np.ndarray, by_card: np.ndarray, result: np.ndarray, *, showdown: bool
    ) -> np.ndarray:
        """Sum directly when subtracting blockers can erase a small compatible weight."""
        total = weights.sum()
        if total == 0:
            return result
        a, b = self.cards
        surviving = total - by_card[a] - by_card[b] + weights
        uncertain = np.flatnonzero(surviving <= 32 * np.finfo(float).eps * total)
        if uncertain.size:
            active = np.flatnonzero(weights)
            left, right = a[uncertain, None], b[uncertain, None]
            across, down = a[active], b[active]
            live = (left != across) & (left != down) & (right != across) & (right != down)
            direct = live * weights[active]
            if showdown:
                direct *= np.sign(self.ranks[active] - self.ranks[uncertain, None])
            result[uncertain] = direct.sum(axis=1)
        return result

    def compatible_mass(self, weights: np.ndarray) -> np.ndarray:
        a, b = self.cards
        by_card = np.bincount(a, weights=weights, minlength=52)
        by_card += np.bincount(b, weights=weights, minlength=52)
        # The exact combo shares both cards and was subtracted twice.
        mass = np.maximum(0, weights.sum() - by_card[a] - by_card[b] + weights)
        return self._restore_small_masses(weights, by_card, mass, showdown=False)

    def joint_mass(self) -> float:
        return float(self.weights[0] @ self.compatible_mass(self.weights[1]))

    def showdown_mass(self, weights: np.ndarray) -> np.ndarray:
        """Compatible opponent weight that loses minus compatible weight that wins."""
        ranks, count = self.ranks, self.rank_count
        totals = np.bincount(ranks, weights=weights, minlength=count)
        card_ranks = self.cards * count + ranks
        a, b = card_ranks
        card_totals = np.bincount(a, weights=weights, minlength=52 * count)
        card_totals += np.bincount(b, weights=weights, minlength=52 * count)
        card_totals = card_totals.reshape(52, count)
        # Marginal mass with a worse rank minus mass with a better rank, omitting ties.
        margin = totals.sum() - 2 * totals.cumsum() + totals
        by_card = card_totals.sum(axis=1)
        card_margin = by_card[:, None] - 2 * card_totals.cumsum(axis=1)
        card_margin += card_totals
        ca, cb = self.cards
        result = margin[ranks] - card_margin[ca, ranks] - card_margin[cb, ranks]
        return self._restore_small_masses(weights, by_card, result, showdown=True)
