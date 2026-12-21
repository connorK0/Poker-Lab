"""Summarize all completed local practice hands in big blinds."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

from poker_lab.evaluation.intervals import t_interval
from poker_lab.play.allin_ev import all_in_result
from poker_lab.play.data import DataDir
from poker_lab.play.review import effective_stack, owner_hands
from poker_lab.schema import HandHistory, redact_hole_cards

_saved_ev = lru_cache(maxsize=4096)(all_in_result)


def _rate(per_hand: list[float]) -> dict:
    if not per_hand:
        return {"mean": None, "lower": None, "upper": None, "half_width": None}
    iv = t_interval(per_hand)
    return {
        "mean": 100 * iv.estimate,
        "lower": 100 * iv.lower if iv.n > 1 else None,
        "upper": 100 * iv.upper if iv.n > 1 else None,
        "half_width": 100 * iv.half_width if iv.n > 1 else None,
    }


def _summary(rows: list[dict]) -> dict:
    return {
        "hands": len(rows),
        "adjusted": sum(row["adjusted"] for row in rows),
        "actual": _rate([row["actual"] for row in rows]),
        "ev": _rate([row["ev"] for row in rows]),
    }


def _game(session: str, hand: HandHistory) -> tuple[str, str]:
    if session.startswith("pf-"):
        return "Push/fold", "Adaptive push/fold model"
    if session.startswith("mr-"):
        return "Restricted preflop", "Preflop equilibrium"
    mode = "Heads-up match" if hand.metadata.get("match") == "true" else "Hold’em practice"
    opponent = {
        "bots": "Archetype bots",
        "advisor": "Advisors",
        "model": "Computed model",
        "network": "Learned network",
    }.get(hand.metadata.get("opponents"), "Unknown")
    return mode, opponent


def dashboard_report(data: DataDir) -> dict:
    series, sessions = [], []
    groups: dict[str, dict] = {
        "mode": defaultdict(list),
        "stack": defaultdict(list),
        "opponent": defaultdict(list),
    }
    for session in reversed(data.saved_sessions()):
        rows = []
        for hand, seat in owner_hands(data, session):
            mode, opponent = _game(session, hand)
            result = _saved_ev(redact_hole_cards(hand, seat), seat)
            big = hand.table.big_blind
            row = {
                "actual": result.actual / big,
                "ev": result.ev / big,
                "chips": result.actual,
                "ev_chips": result.ev,
                "adjusted": result.adjusted,
            }
            rows.append(row)
            for dimension, key in (
                ("mode", mode),
                ("stack", effective_stack(hand)),
                ("opponent", opponent),
            ):
                groups[dimension][key].append(row)
        if rows:
            sessions.append(
                {
                    "session_id": session,
                    "chips": sum(r["chips"] for r in rows),
                    "ev_chips": sum(r["ev_chips"] for r in rows),
                    **_summary(rows),
                }
            )
            series.extend({"session_id": session, **row} for row in rows)
    return {
        **_summary(series),
        "series": series,
        "sessions": sessions,
        "groups": {
            dimension: [{"label": key, **_summary(rows)} for key, rows in sorted(by_key.items())]
            for dimension, by_key in groups.items()
        },
    }
