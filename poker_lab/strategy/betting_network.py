"""The learned betting network as a heads-up hold'em player (Phase 3, Steps 65 and 66).

The network is the round-3 ensemble of the registered seed-2026 study (Step 66), which qualified
it in full matches against bots, the computed opponent and pot odds. It is five
small MLPs that read 27 features of a decision and predict, for four heads (fold, half pot, pot,
all-in), the gain in big blinds over checking or calling. The player takes the menu action with
the largest predicted gain, checking or calling when none is positive, and plays pot odds where
no bet or raise is legal. That is the player the study measured; this module reproduces the
experiment's ``NetworkAgent`` (``experiments/holdem_betting_round2.py``) for the practice page,
and a test checks that both choose the same action.

Inference is NumPy only. The weights ship with the package as plain arrays
(``data/betting_network.npz``, read with ``allow_pickle=False``) and are checked against a pinned
SHA-256 before use.

Information firewall: the player reads one ``SeatView`` at a time (public information and its
own cards) and keeps nothing from one hand to the next; it has no ``hand_completed`` hook.
"""

from __future__ import annotations

import hashlib
import random
import time
from pathlib import Path

import numpy as np

from poker_lab.engine.agent import Agent, Decision, DecisionKind, clamp_raise
from poker_lab.exploit.lbr.agent import POT_FRACTIONS, LBRConfig, LocalBestResponse
from poker_lab.exploit.lbr.equity import EquityCache, blocked_mask, cards_to_ids, combo_index
from poker_lab.exploit.lbr.opponent_fit import FLOP_SAMPLE
from poker_lab.schema import ActionType, SeatView, Street
from poker_lab.strategy.base import StrategyAgent
from poker_lab.strategy.baselines import PotOddsStrategy

WEIGHTS = Path(__file__).parent / "data" / "betting_network.npz"
WEIGHTS_SHA256 = "be1904e1d4e2286e2a2b99075a91b54dce62bc0600c6d4c6ccec22fdb73f0fea"
BIG_BLIND = 2  # the network was trained at blinds 1/2 with 100 bb stacks
HEADS = ("fold", "half", "pot", "all_in")
STREETS = (Street.PREFLOP, Street.FLOP, Street.TURN, Street.RIVER)
AGGRESSIVE = (ActionType.BET, ActionType.RAISE)
MENU = LBRConfig(actions=("fold", "call", "half", "pot", "allin"), flop_sample=FLOP_SAMPLE)
REFERENCE = Decision.check_call()


class NetworkUnavailable(RuntimeError):
    """The weights file is missing, unreadable or not the pinned network."""


def load_weights(path: Path = WEIGHTS, sha256: str | None = WEIGHTS_SHA256) -> dict:
    """The ensemble's arrays, after checking the file's SHA-256 (skip with ``sha256=None``)."""
    try:
        raw = Path(path).read_bytes()
    except OSError as e:
        raise NetworkUnavailable(f"cannot read the betting network: {e}") from e
    if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
        raise NetworkUnavailable("the betting network file is not the pinned version")
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except (OSError, ValueError) as e:
        raise NetworkUnavailable(f"cannot load the betting network: {e}") from e


def forward(arrays: dict, x: np.ndarray) -> np.ndarray:
    """Mean predicted gains in bb over the ensemble's members."""
    z = (np.asarray(x, dtype=np.float32) - arrays["mean"]) / arrays["std"]
    members = sum(k.endswith("_w0") for k in arrays)
    outputs = []
    for i in range(members):
        h, j = z, 0
        while f"net{i}_w{j}" in arrays:
            if j:
                h = np.maximum(h, 0)
            h = h @ arrays[f"net{i}_w{j}"].T + arrays[f"net{i}_b{j}"]
            j += 1
        outputs.append(h)
    return np.mean(outputs, axis=0) * arrays["scale"]


def board_texture(cards) -> tuple[float, float, float, float]:
    ranks = sorted("23456789TJQKA".index(c[0]) + 2 for c in cards)
    suits = [c[1] for c in cards]
    return (
        max(ranks, default=0) / 14,
        float(len(ranks) - len(set(ranks))),
        float(max((suits.count(s) for s in set(suits)), default=0)),
        (max(ranks) - min(ranks)) / 12 if ranks else 0.0,
    )


def hand_equity(view: SeatView, equity: EquityCache) -> float:
    """The actor's equity against one uniformly random hand, before or after the flop."""
    own = cards_to_ids(view.hole_cards)
    hero = combo_index(*own)
    board = tuple(cards_to_ids(view.public.board))
    if board:
        return float(equity.equity_vs_random(board)[hero])
    live = ~blocked_mask(own)
    return float(equity.equity_vs_combos(hero, ())[live].mean())


def features(view: SeatView, equity: EquityCache) -> np.ndarray:
    """The 27 inputs: only the actor's cards and public information."""
    pub, legal = view.public, view.legal
    bb = BIG_BLIND
    me = pub.index_of(view.seat)
    hero_stack, villain_stack = pub.stacks[me], pub.stacks[1 - me]
    pot_after = pub.pot + legal.call_amount
    raises = [a for a in pub.actions if a.action_type in AGGRESSIVE]
    last = raises[-1].seat if raises else None
    ranks = sorted(("23456789TJQKA".index(c[0]) + 2 for c in view.hole_cards), reverse=True)
    return np.array(
        [
            *(float(pub.street is s) for s in STREETS),
            float(pub.button_seat == view.seat),
            float(legal.can_fold),
            np.log1p(pub.pot / bb),
            np.log1p(legal.call_amount / bb),
            legal.call_amount / pot_after,
            np.log1p(hero_stack / bb),
            np.log1p(villain_stack / bb),
            np.log1p(min(hero_stack, villain_stack) / pot_after),
            np.log1p(legal.max_raise_to / bb),
            hand_equity(view, equity),
            ranks[0] / 14,
            ranks[1] / 14,
            float(view.hole_cards[0][1] == view.hole_cards[1][1]),
            float(ranks[0] == ranks[1]),
            *board_texture(pub.board),
            sum(a.seat == view.seat for a in raises),
            sum(a.seat != view.seat for a in raises),
            sum(a.street is pub.street for a in raises),
            float(last == view.seat),
            float(last is not None and last != view.seat),
        ],
        dtype=np.float32,
    )


def action_label(view: SeatView, action: Decision) -> str:
    if action.kind is not DecisionKind.BET_RAISE:
        return action.kind.value
    if action.to_amount == view.legal.max_raise_to:
        return "all_in"
    pub, legal = view.public, view.legal
    sizes = {
        size: clamp_raise(legal, pub.max_street_bet + f * (pub.pot + legal.call_amount))
        for size, f in POT_FRACTIONS.items()
        if size in ("half", "pot")
    }
    if sizes["half"] == sizes["pot"]:
        return "shared_min_raise"
    return next(size for size, amount in sizes.items() if amount == action.to_amount)


def heads_of(view: SeatView, action: Decision) -> tuple[str, ...]:
    """The heads that value an action; a shared minimum raise feeds both raise heads."""
    if action == REFERENCE:
        return ()
    label = action_label(view, action)
    return ("half", "pot") if label == "shared_min_raise" else (label,)


class NetworkPlayer(Agent):
    """The network's best menu action, or pot odds where no bet or raise is legal.

    An error while choosing also falls back to pot odds for that one decision. ``stats`` counts
    the sources of the decisions and ``ms`` keeps each decision's time.
    """

    def __init__(self, arrays: dict, seed: int) -> None:
        self.arrays = arrays
        self.fallback = StrategyAgent(PotOddsStrategy(seed=seed))
        self.menu = LocalBestResponse(None, MENU)  # only its candidate list is used
        self.equity = EquityCache(flop_sample=MENU.flop_sample)  # keyed by cards, not hands
        self.stats = {"network": 0, "no_raise": 0, "errors": 0}
        self.choices: dict[str, int] = {}
        self.ms: list[float] = []

    def choose(self, view: SeatView) -> Decision:
        prediction = forward(self.arrays, features(view, self.equity)[None, :])[0]
        best, choice = 0.0, REFERENCE
        for action in self.menu.candidates(view):
            names = heads_of(view, action)
            if names:
                value = float(np.mean([prediction[HEADS.index(n)] for n in names]))
                if value > best:
                    best, choice = value, action
        return choice

    def act(self, view: SeatView, rng: random.Random) -> Decision:
        start = time.perf_counter()
        try:
            if not view.legal.can_bet_or_raise:
                self.stats["no_raise"] += 1
                return self.fallback.act(view, rng)
            try:
                choice = self.choose(view)
            except Exception:  # never stall the table: play pot odds instead
                self.stats["errors"] += 1
                return self.fallback.act(view, rng)
            self.stats["network"] += 1
            name = "check_call" if choice == REFERENCE else action_label(view, choice)
            self.choices[name] = self.choices.get(name, 0) + 1
            return choice
        finally:
            self.ms.append(1000 * (time.perf_counter() - start))

    def summary(self) -> dict:
        ms = np.asarray(self.ms) if self.ms else np.zeros(1)
        return {
            **self.stats,
            "choices": dict(self.choices),
            "decisions": len(self.ms),
            "ms_median": float(np.median(ms)),
            "ms_p95": float(np.percentile(ms, 95)),
        }
