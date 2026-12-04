"""The replay and PHH paths use an owner's visible copy of saved hands."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from poker_lab.engine import SeatedPlayer, TableSimulator
from poker_lab.importers.phh import as_imported, hand_from_phh, loads_phh
from poker_lab.play import dashboard, pushfold, review
from poker_lab.play.data import DataDir
from poker_lab.schema import redact_hole_cards
from poker_lab.strategy import PushFoldStrategy, StrategyAgent, fixed_ranges


@pytest.fixture
def saved_practice(tmp_path, monkeypatch):
    monkeypatch.setenv("POKER_LAB_PLAY_DIR", str(tmp_path))
    data = DataDir()
    session = "pf-20261121-120000-0001"
    zero, one = np.zeros(169), np.ones(169)
    hands = []
    for call in (zero, one):
        sim = TableSimulator(
            pushfold.table(),
            [
                SeatedPlayer(0, "you", StrategyAgent(PushFoldStrategy(fixed_ranges(one, call)))),
                SeatedPlayer(1, "model", StrategyAgent(PushFoldStrategy(fixed_ranges(one, call)))),
            ],
            seed=99,
            starting_stack=1000,
            hand_id_prefix="fold-" if call is zero else "show-",
        )
        hand = sim.play_hand()
        data.append_hand(session, hand)
        hands.append(hand)
    return data, session, hands


def test_review_streets_balances_and_hole_card_visibility(saved_practice, monkeypatch):
    data, session, (fold, called) = saved_practice
    # Use fewer preflop boards in this UI accounting check.
    monkeypatch.setattr("poker_lab.play.allin_ev.PREFLOP_SAMPLES", 200)
    listing = review.list_hands(data)
    assert listing["sessions"] == [session]
    assert all(row["stack"] == 10 and row["all_in"] for row in listing["hands"])
    hidden = review.replay_hand(data, session, fold.hand_id)
    assert [frame["name"] for frame in hidden["frames"]] == ["Preflop", "Result"]
    assert all(frame["seats"][1]["cards"] is None for frame in hidden["frames"])
    assert hidden["frames"][0]["pot"] == sum(fold.contributions().values())
    assert hidden["frames"][-1]["pot"] == sum(award.amount for award in fold.payouts)
    assert hidden["ev_bb"] == hidden["actual_bb"]
    replay = review.replay_hand(data, session, called.hand_id)
    assert [len(frame["board"]) for frame in replay["frames"]] == [0, 3, 4, 5, 5]
    assert all(frame["seats"][1]["cards"] is None for frame in replay["frames"][:-1])
    assert replay["frames"][-1]["seats"][1]["cards"]
    assert replay["adjusted"]
    assert replay["ev_bb"] == pytest.approx(20 * replay["equity"] - 10)
    assert all(
        sum(s["stack"] for s in frame["seats"]) + frame["pot"] == 2000
        for frame in replay["frames"][:-1]
    )


def test_selected_hands_and_whole_session_round_trip(saved_practice):
    data, session, hands = saved_practice
    expected = [as_imported(redact_hole_cards(hand, 0)) for hand in hands]
    session_export = review.export_hands(data, {"session_id": session})
    read = [hand_from_phh(hand) for hand in loads_phh(session_export["phh"], many=True)]
    assert read == expected
    assert session_export["filename"] == f"{session}.phhs"
    selected = review.export_hands(data, {"hands": [[session, hands[0].hand_id]]})
    assert [hand_from_phh(hand) for hand in loads_phh(selected["phh"], many=True)] == expected[:1]
    assert read[0].hole_cards_of(1).cards is None
    with pytest.raises(ValueError, match="no longer"):
        review.export_hands(data, {"hands": [[session, "missing"]]})


def test_dashboard_chips_adjusted_results_and_small_sample_intervals(saved_practice, monkeypatch):
    data, session, hands = saved_practice
    monkeypatch.setattr("poker_lab.play.allin_ev.PREFLOP_SAMPLES", 200)
    other = "nl-20261120-120000-0001"
    data.append_hand(other, replace(hands[0], metadata={"opponents": "advisor", "match": "true"}))
    report = dashboard.dashboard_report(data)
    assert report["hands"] == 3
    assert report["adjusted"] == 1
    assert [row["session_id"] for row in report["sessions"]] == [other, session]
    assert [row["session_id"] for row in report["series"]] == [other, session, session]
    chips = [row["chips"] for row in report["series"]]
    assert chips == [hands[0].net_results()[0]] * 2 + [hands[1].net_results()[0]]
    assert report["actual"]["mean"] == pytest.approx(np.mean(chips))
    assert report["actual"]["lower"] < report["actual"]["mean"] < report["actual"]["upper"]
    assert report["sessions"][0]["actual"]["half_width"] is None
    assert report["sessions"][1]["ev_chips"] == pytest.approx(
        sum(row["ev_chips"] for row in report["series"][1:])
    )
    assert [g["label"] for g in report["groups"]["mode"]] == ["Heads-up match", "Push/fold"]
    assert [g["label"] for g in report["groups"]["opponent"]] == [
        "Adaptive push/fold model",
        "Advisors",
    ]
    assert report["groups"]["stack"][0]["label"] == 10
    assert report["groups"]["stack"][0]["hands"] == 3
