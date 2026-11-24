from dataclasses import replace

import pytest

from poker_lab.bots.adaptive_holdem import AdaptiveHoldemBot
from poker_lab.engine.basic_agents import CallingAgent
from poker_lab.schema import Action, HandHistory, HandStatus, SeatInfo, TableConfig


def example(kind: str, amount: int) -> HandHistory:
    return HandHistory(
        "example",
        TableConfig("test", 2, 1, 2),
        0,
        (SeatInfo(0, "hero", 200, "SB"), SeatInfo(1, "opponent", 200, "BB")),
        (Action(0, "preflop", kind, amount, amount),),
    )


def test_adaptive_opponent_tracks_public_aggression_in_a_rolling_window():
    adaptive = AdaptiveHoldemBot(CallingAgent(), CallingAgent(), "hero", window=2, min_decisions=2)
    attack = example("raise", 8)
    passive = example("call", 2)
    with pytest.raises(ValueError, match="completed"):
        adaptive.hand_completed(replace(attack, status=HandStatus.IN_PROGRESS))
    adaptive.hand_completed(attack)
    assert not adaptive.defensive
    adaptive.hand_completed(attack)
    assert adaptive.defensive
    assert adaptive.switches == 1
    adaptive.hand_completed(passive)
    assert adaptive.defensive
    adaptive.hand_completed(passive)
    assert not adaptive.defensive
    assert adaptive.switches == 2
