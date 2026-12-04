"""Read saved practice hands as the owner's seat for replay and PHH export."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator

from poker_lab.importers.phh import dumps_phh
from poker_lab.play.allin_ev import all_in_result
from poker_lab.play.data import DataDir
from poker_lab.play.present import action_lines, describe_hand
from poker_lab.schema import ActionType, HandHistory, Street, redact_hole_cards


def owner_hands(data: DataDir, session_id: str) -> Iterator[tuple[HandHistory, int]]:
    for hand in data.completed_hands(session_id):
        try:
            seat = hand.seat_of("you")
        except KeyError:
            continue
        yield hand, seat


def effective_stack(hand: HandHistory) -> float:
    """Starting effective stack, in big blinds, at the shortest seat on the table."""
    return min(seat.starting_stack for seat in hand.seats) / hand.table.big_blind


def list_hands(data: DataDir) -> dict:
    sessions, hands = [], []
    for session_id in data.saved_sessions():
        mode = {"pf": "Push/fold", "mr": "Restricted preflop", "nl": "Hold’em"}[session_id[:2]]
        start = len(hands)
        for i, (hand, seat) in enumerate(owner_hands(data, session_id), 1):
            number = hand.metadata.get("hand_number", "")
            hole = hand.hole_cards_of(seat)
            hands.append(
                {
                    "session_id": session_id,
                    "hand_id": hand.hand_id,
                    "number": int(number) + 1 if number.isdecimal() else i,
                    "mode": mode,
                    "stack": effective_stack(hand),
                    "net_bb": hand.net_results()[seat] / hand.table.big_blind,
                    "all_in": any(action.is_all_in for action in hand.actions),
                    "your_cards": [obs.card for obs in hole.cards] if hole and hole.cards else [],
                }
            )
        if len(hands) > start:
            sessions.append(session_id)
    return {"sessions": sessions, "hands": hands}


def replay_hand(data: DataDir, session_id: str, hand_id: str) -> dict:
    for hand, seat in owner_hands(data, session_id):
        if hand.hand_id == hand_id:
            return _replay(redact_hole_cards(hand, seat), seat)
    raise ValueError("hand is no longer in the saved history")


def _replay(hand: HandHistory, hero: int) -> dict:
    final = describe_hand(hand, hero)
    big = hand.table.big_blind
    board = hand.board_cards()
    opening_stacks = {s.seat: s.starting_stack for s in hand.seats}
    stacks = opening_stacks.copy()
    folded = set()
    frames = []
    previous_actions = 0
    for street in Street:
        if len(board) < street.board_size:
            break
        actions = tuple(a for a in hand.actions if a.street is street)
        for action in actions:
            stacks[action.seat] -= action.amount
            if action.action_type is ActionType.FOLD:
                folded.add(action.seat)
        frames.append(
            {
                "name": street.value.capitalize(),
                "board": board[: street.board_size],
                "pot": sum(opening_stacks.values()) - sum(stacks.values()),
                "seats": [
                    {
                        **seat,
                        "stack": stacks[seat["seat"]],
                        "folded": seat["seat"] in folded,
                        "cards": seat["cards"] if seat["you"] else None,
                        "paid": 0,
                        "net": None,
                    }
                    for seat in final["seats"]
                ],
                "actions": action_lines(actions, board, hand.seats, hero, big)[
                    int(bool(actions) and street is not Street.PREFLOP) :
                ],
            }
        )
        previous_actions += len(actions) + int(bool(actions) and street is not Street.PREFLOP)
    terminal_actions = final["actions"][previous_actions:]
    returns = [
        f"{'You' if award.seat == hero else hand.seat_info(award.seat).player_id}"
        f" receives {award.amount / big:g} bb in uncalled chips"
        for award in hand.uncalled_returns
    ]
    frames.append(
        {
            "name": "Result",
            "board": final["board"],
            "pot": final["pot"] + hand.rake,
            "seats": final["seats"],
            "actions": returns + terminal_actions,
        }
    )
    result = all_in_result(hand, hero)
    return {
        "big_blind": big,
        "frames": frames,
        "actual_bb": result.actual / big,
        "ev_bb": result.ev / big,
        "adjusted": result.adjusted,
        "equity": result.equity,
        "method": result.method,
    }


def export_hands(data: DataDir, body: object) -> dict[str, str]:
    if not isinstance(body, dict):
        raise ValueError("expected a session ID or selected hands")
    if set(body) == {"session_id"} and isinstance(body["session_id"], str):
        session_id = body["session_id"]
        selected = [redact_hole_cards(hand, seat) for hand, seat in owner_hands(data, session_id)]
        filename = f"{session_id}.phhs"
    elif set(body) == {"hands"} and isinstance(body["hands"], list):
        groups = defaultdict(set)
        for pair in body["hands"]:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not all(isinstance(value, str) and value for value in pair)
            ):
                raise ValueError("each hand must include its session ID and hand ID")
            groups[pair[0]].add(pair[1])
        selected = []
        for session_id, hand_ids in sorted(groups.items(), key=lambda item: item[0][3:]):
            found = set()
            for hand, seat in owner_hands(data, session_id):
                if hand.hand_id in hand_ids:
                    selected.append(redact_hole_cards(hand, seat))
                    found.add(hand.hand_id)
            if found != hand_ids:
                raise ValueError("a selected hand is no longer in the saved history")
        filename = "poker-lab-selected.phhs"
    else:
        raise ValueError("expected a session ID or selected hands")
    if not selected:
        raise ValueError("there are no hands to export")
    return {"filename": filename, "phh": dumps_phh(selected)}
