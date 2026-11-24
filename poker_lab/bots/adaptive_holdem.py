"""A synthetic opponent that responds to the hero's recent public aggression."""

import random
from collections import deque

from poker_lab.engine.agent import Agent, Decision
from poker_lab.schema import HandHistory, SeatView


class AdaptiveHoldemBot(Agent):
    """Switch between two stateless policies using only completed-hand action logs.

    Opponents initially apply pressure. If the hero bets or raises often enough, they
    switch to the call-down policy. A lower threshold allows them to resume pressure.
    """

    def __init__(
        self,
        pressure: Agent,
        call_down: Agent,
        hero_id: str,
        *,
        window: int = 12,
        min_decisions: int = 12,
        enter: float = 0.40,
        exit: float = 0.26,
    ) -> None:
        if min_decisions < 1 or window < 1 or not 0 <= exit < enter <= 1:
            raise ValueError("invalid adaptation window or thresholds")
        self.pressure = pressure
        self.call_down = call_down
        self.hero_id = hero_id
        self.min_decisions = min_decisions
        self.enter = enter
        self.exit = exit
        self.history: deque[tuple[int, int]] = deque(maxlen=window)
        self.defensive = False
        self.switches = 0

    def act(self, view: SeatView, rng: random.Random) -> Decision:
        policy = self.call_down if self.defensive else self.pressure
        return policy.act(view, rng)

    def hand_completed(self, hand: HandHistory) -> None:
        if not hand.is_complete:
            raise ValueError("adaptation requires a completed hand")
        hero = hand.seat_of(self.hero_id)
        actions = [
            a.action_type for a in hand.actions if a.seat == hero and a.action_type.is_decision
        ]
        self.history.append((sum(a.is_aggressive for a in actions), len(actions)))
        total = sum(n for _, n in self.history)
        if total < self.min_decisions:
            return
        aggression = sum(n for n, _ in self.history) / total
        defensive = aggression >= self.enter or (self.defensive and aggression > self.exit)
        self.switches += int(defensive != self.defensive)
        self.defensive = defensive
