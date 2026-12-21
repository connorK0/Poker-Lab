"""Play against the model (``poker_lab.play``): firewall, session loop, HTTP validation, bind."""

from __future__ import annotations

import dataclasses
import http.client
import json
import random
import socket
import threading
import time

import numpy as np
import pytest

from poker_lab.engine import CallingAgent, SeatedPlayer, TableSimulator
from poker_lab.engine.agent import IllegalActionError
from poker_lab.games.preflop import CLASS_INDEX, load_matchups
from poker_lab.play import holdem, pushfold
from poker_lab.play.allin_ev import all_in_result, equity
from poker_lab.play.channel import StaleDecision
from poker_lab.play.coach import MIN_RAISE_MODEL_RANGES, MODEL_RANGES, coach_report
from poker_lab.play.data import REPO_ROOT, DataDir
from poker_lab.play.server import Handler, PlayServer
from poker_lab.play.session import Session, Settings
from poker_lab.schema import (
    FULL_DECK,
    ActionType,
    CardObservation,
    HandHistory,
    HandStatus,
    HoleCards,
)
from poker_lab.strategy import PushFoldStrategy, StrategyAgent, fixed_ranges
from tests.helpers import reachable_card_strings

CAL = pushfold.CalibrationConfig(bots=6, sizes=(10, 25), draws=40, posterior_draws=300, workers=1)
CLF = holdem.ClassifierConfig(
    per_archetype=6, hands=100, sizes=(25, 50, 100), windows_max=3, workers=1
)
KW = {"calibration": CAL, "classifier": CLF}
YOU, MODEL = 0, 1


@pytest.fixture(scope="module")
def thresholds():
    return pushfold.calibrate_thresholds(10, CAL)


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    """A data folder whose classifier rows and thresholds are computed once for the module."""
    root = tmp_path_factory.mktemp("play")
    data = DataDir(root)
    holdem.training_rows(CLF, data.cache)
    return root


def _wide_human() -> StrategyAgent:
    """A scripted 'person': pushes 60% and calls 40% of hands (a loose player)."""
    ranges = fixed_ranges(np.full(169, 0.6), np.full(169, 0.4))
    return StrategyAgent(PushFoldStrategy(ranges))


def _pf_hands(thresholds, n=60, seed=3):
    model = pushfold.PushFoldModel(10, thresholds, draws=300, check_draws=40)
    players = [
        SeatedPlayer(YOU, pushfold.HUMAN_ID, _wide_human()),
        SeatedPlayer(MODEL, pushfold.MODEL_ID, pushfold.ModelAgent(model)),
    ]
    sim = TableSimulator(pushfold.table(), players, seed=seed, starting_stack=1000)
    return model, list(sim.play(n))


# ---------------------------------------------------------------------------- the firewall


def test_model_never_holds_your_unshown_cards(thresholds):
    model, hands = _pf_hands(thresholds)
    assert len(model.history) == len(hands) == 60
    unshown = 0
    visible: set[str] = set()
    for full, seen in zip(hands, model.history, strict=True):
        assert seen.hand_id == full.hand_id
        mine = seen.hole_cards_of(YOU)
        if full.hole_cards_of(YOU).shown:
            assert mine.cards == full.hole_cards_of(YOU).cards
            visible |= {o.card for o in mine.cards}
        else:
            unshown += 1
            assert mine.cards is None  # the model's copy has no cards for you
        visible |= {o.card for o in full.hole_cards_of(MODEL).cards} | set(full.board_cards())
    assert unshown > 10
    # Nothing reachable from the model (history, posterior, recommender, read) holds a card
    # string it could not have seen.
    assert reachable_card_strings(model) <= visible
    assert reachable_card_strings(model.read()) <= visible


def _swap_your_cards(hand: HandHistory) -> HandHistory:
    """The same hand with different cards for you (only meaningful if you did not show)."""
    used = {o.card for hc in hand.hole_cards for o in hc.cards} | set(hand.board_cards())
    spare = [c for c in FULL_DECK if c not in used][:2]
    hole = tuple(
        HoleCards(hc.seat, tuple(CardObservation(c) for c in spare), hc.shown)
        if hc.seat == YOU
        else hc
        for hc in hand.hole_cards
    )
    return dataclasses.replace(hand, hole_cards=hole)


def test_your_unshown_cards_cannot_change_the_model(thresholds):
    _, hands = _pf_hands(thresholds, n=40, seed=8)
    altered = [h if h.hole_cards_of(YOU).shown else _swap_your_cards(h) for h in hands]
    assert altered != hands
    a = pushfold.PushFoldModel(10, thresholds, history=hands, draws=300, check_draws=40)
    b = pushfold.PushFoldModel(10, thresholds, history=altered, draws=300, check_draws=40)
    assert json.dumps(a.read()) == json.dumps(b.read())


def test_holdem_profile_uses_public_information_only(cache_dir):
    rows = holdem.training_rows(CLF, DataDir(cache_dir).cache)
    model = holdem.HoldemModel(rows)
    bots = holdem.opponents("bots", 6, seed=1, engine="none")  # the first one plays your seat
    players = [SeatedPlayer(YOU, holdem.HUMAN_ID, bots[0][1])]
    players += [SeatedPlayer(i, pid, a) for i, (pid, a, _) in enumerate(bots) if i]
    sim = TableSimulator(holdem.table(6), players, seed=2)
    for hand in sim.play(30):
        model.observe(hand)
    assert model.store.hands_ingested == 30
    assert reachable_card_strings(model) == set()  # counters only, never hands
    read = model.read(6)
    assert abs(sum(a["probability"] for a in read["archetypes"]) - 1) < 1e-9


# ---------------------------------------------------------------------------- all-in EV


def test_equity_is_exact_from_the_flop_and_zero_sum():
    a, b, flop = ("As", "Ah"), ("Kd", "Kc"), ("2s", "7d", "9c")
    e1, m1 = equity(a, b, flop, "x")
    e2, _ = equity(b, a, flop, "x")
    assert m1 == "exact"
    assert e1 + e2 == pytest.approx(1.0, abs=1e-12)


def test_preflop_equity_is_seeded_monte_carlo_close_to_the_table():
    e1, m1 = equity(("As", "Ah"), ("Kd", "Kc"), (), "hand-1")
    e2, _ = equity(("As", "Ah"), ("Kd", "Kc"), (), "hand-1")
    assert m1 == "monte_carlo"
    assert e1 == e2
    m = load_matchups()
    assert e1 == pytest.approx(m.equity[CLASS_INDEX["AA"], CLASS_INDEX["KK"]], abs=0.015)


def test_all_in_ev_is_zero_sum_and_unadjusted_without_an_all_in(thresholds):
    _, hands = _pf_hands(thresholds, n=60, seed=4)
    adjusted = 0
    for h in hands:
        r0, r1 = all_in_result(h, YOU), all_in_result(h, MODEL)
        assert r0.actual + r1.actual == 0
        if r0.adjusted:
            adjusted += 1
            assert r0.ev + r1.ev == pytest.approx(0.0, abs=1e-6)
        else:
            assert r0.ev == r0.actual
    assert adjusted > 5


# ---------------------------------------------------------------------------- the session loop


def _wait(session, pred, timeout=60.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = session.state()
        assert st["session"]["status"] != "error", st["session"]["error"]
        if pred(st):
            return st
        time.sleep(0.01)
    raise AssertionError("timed out")


def _play(session, hands, choose):
    played = 0
    while True:
        st = _wait(session, lambda s: s["turn"] or s["session"]["status"] == "hand_over")
        if st["turn"]:
            session.submit({"token": st["turn"]["token"], **choose(st["turn"])})
            continue
        played += 1
        if played == hands:
            return
        session.next_hand()


def test_push_fold_session_loop(cache_dir, thresholds):
    data = DataDir(cache_dir)
    s = Session(Settings.parse({"mode": "pushfold", "stack_bb": 10, "seed": 5}), data, **KW)
    rng = random.Random(0)

    def choose(turn):
        assert turn["your_cards"]
        assert len(turn["your_cards"]) == 2
        actions = [b["action"] for b in turn["buttons"]]
        assert actions in (["fold", "allin"], ["fold", "call"])
        return {"action": rng.choice(actions)}

    st = _wait(s, lambda x: x["turn"] or x["session"]["status"] == "hand_over")
    skipped = 0
    while not st["turn"]:  # the model folded its small blind: no decision for you
        skipped += 1
        s.next_hand()
        st = _wait(s, lambda x: x["turn"] or x["session"]["status"] == "hand_over")
    t = st["turn"]
    if t["legal"]["can_raise"]:  # push/fold only: no smaller raise, no limp
        with pytest.raises(IllegalActionError):
            s.submit({"token": t["token"], "action": "raise", "amount": t["legal"]["min_raise_to"]})
        with pytest.raises(IllegalActionError):
            s.submit({"token": t["token"], "action": "call"})
    with pytest.raises(StaleDecision):
        s.submit({"token": t["token"] + 1, "action": "fold"})
    played_ranges = s.model.strategy.ranges(s.settings.stack_bb)
    _play(s, 15, choose)
    report = s.end()
    assert report["results"]["hands"] == 15 + skipped
    assert sum(x["net_bb"] for x in s.log) == pytest.approx(report["results"]["bb"])
    assert report["model"]["advised"]["rank"] >= 1
    lines = data.hands_path(s.id).read_text().splitlines()
    assert len(lines) == 15 + skipped
    recorded = json.loads(json.loads(lines[skipped])["metadata"][MODEL_RANGES])
    np.testing.assert_array_equal(recorded, played_ranges)
    assert json.loads(data.report_path(s.id).read_text())["session_id"] == s.id
    assert s.state()["read"] is None  # the read is off by default
    # A new session at the same stack starts from these hands unless it is fresh.
    s2 = Session(Settings.parse({"mode": "pushfold", "stack_bb": 10, "seed": 6}), data, **KW)
    st = _wait(s2, lambda x: x["turn"] or x["session"]["status"] == "hand_over")
    s2.set_read(True)
    assert s2.state()["read"]["earlier_hands"] >= 15
    s2.end()


def test_restricted_preflop_saves_without_training(tmp_path_factory, monkeypatch):
    tmp_path = tmp_path_factory.mktemp("mr")
    monkeypatch.setenv("POKER_LAB_PLAY_DIR", str(tmp_path))

    def unexpected_training(*args, **kwargs):
        pytest.fail("restricted preflop should only solve the equilibrium")

    monkeypatch.setattr(holdem, "training_rows", unexpected_training)
    monkeypatch.setattr(pushfold, "calibrate_thresholds", unexpected_training)
    data = DataDir()
    session = Session(Settings.parse({"mode": "minraise", "stack_bb": 25, "seed": 1}), data)
    try:
        start = _wait(session, lambda state: state["turn"] is not None)
        turn = start["turn"]
        assert session.id.startswith("mr-")
        assert turn["buttons"] == [
            {"action": "fold"},
            {"action": "allin", "label": "Shove"},
            {"action": "raise", "label": "Min-raise", "amount": 200},
        ]
        with pytest.raises(IllegalActionError, match="as shown"):
            session.submit({"token": turn["token"], "action": "raise", "amount": 300})
        session.submit({"token": turn["token"], "action": "raise", "amount": 200})
        next_state = _wait(
            session,
            lambda state: state["session"]["status"] == "hand_over"
            or (state["turn"] is not None and state["turn"]["token"] != turn["token"]),
        )
        if next_state["turn"]:
            follow_up = next_state["turn"]
            assert [b["action"] for b in follow_up["buttons"]] == ["fold", "call"]
            session.submit({"token": follow_up["token"], "action": "fold"})
            _wait(session, lambda state: state["session"]["status"] == "hand_over")

        (hand,) = data.completed_hands(session.id)
        ranges = json.loads(hand.metadata[MIN_RAISE_MODEL_RANGES])
        assert np.asarray(ranges).shape == (5, 169)
        report = coach_report(data, "minraise")
        assert report["hands"] == 1
        assert report["model_scored"] == report["decisions"]
        assert report["rows"][0]["action"] == "Min-raise"
        assert report["model_bb"] == pytest.approx(report["equilibrium_bb"])
        assert coach_report(data)["hands"] == 0
        assert session.end()["results"]["hands"] == 1
        session.delete_hand(hand.hand_id)
        assert coach_report(data, "minraise")["hands"] == 0
        assert len(list((tmp_path / "deleted" / session.id).glob("*.jsonl"))) == 1
    finally:
        session.end()


@pytest.mark.parametrize(("opponents", "players"), [("bots", 6), ("advisor", 2), ("network", 2)])
def test_holdem_session_loop(cache_dir, opponents, players):
    data = DataDir(cache_dir)
    settings = Settings.parse(
        {"mode": "holdem", "players": players, "opponents": opponents, "seed": 9}
    )
    s = Session(settings, data, **KW)
    turns = []

    def choose(turn):
        turns.append(turn)
        legal = turn["legal"]
        if legal["can_raise"] and turn["street"] == "preflop":
            return {"action": "raise", "amount": legal["min_raise_to"]}
        return {"action": "check" if legal["can_check"] else "call"}

    _play(s, 5, choose)
    hands = {h.hand_id: h for h in data.earlier_hands("nl") if h.hand_id.startswith(s.id + "-")}
    assert any(e["kind"] == "raise" for t in turns for e in t["events"])
    for turn in turns:
        hand = hands[turn["hand_id"]]
        assert [seat["seat"] for seat in turn["seats"] if seat["actor"]] == [YOU]
        assert [seat["seat"] for seat in turn["seats"] if seat["button"]] == [hand.button_seat]
        assert all("cards" not in seat for seat in turn["seats"])
        for event, action in zip(turn["events"], hand.actions[: len(turn["events"])], strict=True):
            assert (event["seat"], event["street"], event["kind"]) == (
                action.seat,
                action.street.value,
                action.action_type.value,
            )
            assert event["amount"] == (
                action.total_bet if action.action_type is ActionType.RAISE else action.amount
            )
            assert event["all_in"] is action.is_all_in
    last = s.state()["last_hand"]
    hand = hands[last["hand_id"]]
    assert last["pot"] == sum(award.amount for award in hand.payouts)
    for seat in last["seats"]:
        hc = hand.hole_cards_of(seat["seat"])
        assert seat["paid"] == sum(
            award.amount for award in hand.payouts if award.seat == seat["seat"]
        )
        assert seat["button"] == (seat["seat"] == hand.button_seat)
        if not seat["you"] and not hc.shown:
            assert seat["cards"] is None
    s.set_read(True)
    read = s.state()["read"]
    assert read["hands"] == 5
    report = s.end()
    assert len(report["opponents"]) == players - 1
    if opponents == "advisor":
        assert report["model"]["exploit"]["kind"] == "heuristic"
    elif opponents == "network":
        assert report["opponents"][0]["kind"] == "learned"
        assert report["network"]["decisions"] > 0
        assert report["network"]["errors"] == 0
    else:
        assert all("archetype" in o for o in report["opponents"])


def test_settings_validation():
    ok = Settings.parse({"mode": "holdem", "players": 2, "opponents": "advisor", "engine": "none"})
    assert ok.players == 2
    for bad in (
        [],
        {"mode": "omaha"},
        {"mode": "pushfold", "stack_bb": 4},
        {"mode": "pushfold", "stack_bb": 21},
        {"mode": "pushfold", "stack_bb": True},
        {"mode": "pushfold", "stack_bb": 10.0},
        {"mode": "pushfold", "fresh": 1},
        {"mode": "holdem", "players": 3},
        {"mode": "holdem", "opponents": "humans"},
        {"mode": "holdem", "engine": "magic"},
        {"mode": "holdem", "engine": [1]},
        {"mode": "holdem", "engine": {}},
        {"mode": "pushfold", "seed": -1},
        {"mode": "pushfold", "extra": 1},
    ):
        with pytest.raises(ValueError, match=r"must|unknown"):
            Settings.parse(bad)
    for heads_up_only in ("model", "network"):
        with pytest.raises(ValueError, match="heads-up"):
            Settings.parse({"mode": "holdem", "players": 6, "opponents": heads_up_only})


def test_holdem_reloads_only_the_owner_at_matching_tables(cache_dir, tmp_path, monkeypatch):
    data = DataDir(tmp_path)
    rows = holdem.training_rows(CLF, DataDir(cache_dir).cache)
    monkeypatch.setattr(holdem, "training_rows", lambda *args: rows)
    settings = Settings("holdem", players=2, opponents="advisor", seed=98)
    old = Session(settings, data, **KW)
    try:
        _play(old, 3, lambda t: {"action": "check" if t["legal"]["can_check"] else "fold"})
    finally:
        old.end()
    hands = list(data.earlier_hands("nl"))
    assert len(hands) == 3
    expected = old.model.store.profile(holdem.HUMAN_ID)
    last = hands[-1]
    # Duplicate, other owner, wrong settings, and a live record in the local hand file.
    data.append_hand(old.id, last)
    other_seats = tuple(
        dataclasses.replace(p, player_id="someone") if p.seat == YOU else p for p in last.seats
    )
    for i, changes in enumerate(
        (
            {"seats": other_seats},
            {"metadata": {**last.metadata, "opponents": "bots"}},
            {"metadata": {**last.metadata, "players": "6"}},
            {
                "status": HandStatus.IN_PROGRESS,
                "hole_cards": (),
                "showdown": (),
                "payouts": (),
                "uncalled_returns": (),
                "rake": 0,
            },
        )
    ):
        data.append_hand(
            old.id, dataclasses.replace(last, hand_id=f"{old.id}-{i + 100:06d}", **changes)
        )

    from poker_lab.profiling import profile_store

    count = profile_store.hand_counters
    observed = set()

    def check_public(hand):
        assert hand.is_complete
        assert all(hc.shown or hc.cards is None for hc in hand.hole_cards)
        observed.add(hand.hand_id)
        return count(hand)

    monkeypatch.setattr(profile_store, "hand_counters", check_public)
    for fresh in (False, True):
        resumed = Session(dataclasses.replace(settings, fresh=fresh), data, start=False, **KW)
        resumed._prepare()
        n = 0 if fresh else 3
        assert resumed.read["hands"] == resumed.read["earlier_hands"] == n
        assert resumed.hands == 0
        for store in (resumed.model.store, resumed.agents[0].store):
            assert store.players() == ([] if fresh else [holdem.HUMAN_ID])
            if not fresh:
                assert store.profile(holdem.HUMAN_ID).counters == expected.counters
    assert observed == {h.hand_id for h in hands}


def test_data_folder_must_be_outside_the_repository(tmp_path):
    with pytest.raises(ValueError, match="inside the repository"):
        DataDir(REPO_ROOT / "my-hands")
    DataDir(tmp_path)  # anywhere else is fine


# ---------------------------------------------------------------------------- HTTP


@pytest.fixture
def server(cache_dir):
    srv = PlayServer(0, DataDir(cache_dir), **KW)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.end_session()
    srv.shutdown()
    srv.server_close()


def _req(srv, method, path, body=None, *, ctype="application/json", headers=None, raw=None):
    port = srv.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    h = {"Host": f"127.0.0.1:{port}"} | (headers or {})
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    if data is not None:
        h["Content-Type"] = ctype
    conn.request(method, path, body=data, headers=h)
    res = conn.getresponse()
    payload = res.read()
    conn.close()
    try:
        return res.status, json.loads(payload), res
    except ValueError:
        return res.status, payload, res


def test_delete_saved_holdem_hand_updates_totals_and_keeps_recovery_copy(server):
    settings = Settings.parse(
        {"mode": "holdem", "players": 2, "opponents": "advisor", "fresh": True, "seed": 9}
    )
    s = Session(settings, server.data, **KW)
    with server.session_lock:
        server.session = s

    def choose(turn):
        return {"action": "check" if turn["legal"]["can_check"] else "fold"}

    _play(s, 2, choose)
    before = list(s.log)
    request = {"session_id": s.id, "hand_id": before[1]["hand_id"]}
    status, state, _ = _req(server, "POST", "/api/delete-hand", request)
    assert status == 200
    assert state["results"]["hands"] == 1
    assert state["results"]["bb"] == pytest.approx(before[0]["net_bb"])
    assert state["last_hand"]["hand_id"] == before[0]["hand_id"]
    assert s.model.store.hands_ingested == 1
    assert s.agents[0].store.hands_ingested == 1
    assert [h.hand_id for h in server.data.completed_hands(s.id)] == [before[0]["hand_id"]]
    backups = list((server.data.root / "deleted" / s.id).glob("*.jsonl"))
    assert len(backups) == 1
    assert json.loads(backups[0].read_text())["hand_id"] == request["hand_id"]
    assert _req(server, "POST", "/api/delete-hand", request)[0] == 400
    s.next_hand()
    _play(s, 1, choose)
    assert s.log[-1]["number"] == 3
    s.end()
    with server.session_lock:
        server.session = None  # An earlier session on a later launch.
    status, archived, _ = _req(server, "GET", f"/api/hands?session_id={s.id}")
    assert status == 200
    assert [row["number"] for row in archived["log"]] == [1, 3]
    request["hand_id"] = before[0]["hand_id"]
    assert _req(server, "POST", "/api/delete-hand", request)[0] == 200
    assert [h.hand_id for h in server.data.completed_hands(s.id)] == [s.log[-1]["hand_id"]]


def test_heads_up_match_carries_chips_and_finishes_with_a_winner(server, monkeypatch):
    monkeypatch.setattr(
        holdem, "opponents", lambda *_: [("caller", CallingAgent(), {"archetype": "station"})]
    )
    settings = {"mode": "holdem", "players": 2, "match": True, "fresh": True, "seed": 1}
    assert _req(server, "POST", "/api/new", settings)[0] == 200
    s = server.session
    _play(s, 1, lambda _: {"action": "fold"})
    first = s.state()
    assert [row["chips"] for row in first["match"]["stacks"]] == [199, 201]
    assert _req(server, "POST", "/api/next", {})[0] == 200
    second = _wait(s, lambda state: state["turn"] is not None)["turn"]
    assert [seat["stack"] + seat["bet"] for seat in second["seats"]] == [199, 201]
    assert [seat["seat"] for seat in second["seats"] if seat["button"]] == [1]

    for _ in range(20):
        state = _wait(
            s, lambda state: state["turn"] or state["session"]["status"] in ("ended", "hand_over")
        )
        if state["session"]["status"] == "ended":
            break
        if state["turn"]:
            turn = state["turn"]
            action = (
                "allin"
                if turn["legal"]["can_raise"]
                else "check"
                if turn["legal"]["can_check"]
                else "call"
            )
            s.submit({"token": turn["token"], "action": action})
        else:
            s.next_hand()
    else:
        pytest.fail("deterministic match did not finish")

    assert sorted(row["chips"] for row in state["match"]["stacks"]) == [0, 400]
    assert state["match"]["winner"] in (0, 1)
    assert state["report"]["match"] == state["match"]
    assert _req(server, "POST", "/api/next", {})[0] == 409
    hands = list(server.data.completed_hands(s.id))
    assert [seat.starting_stack for seat in hands[1].seats] == [199, 201]
    assert (
        _req(
            server, "POST", "/api/delete-hand", {"session_id": s.id, "hand_id": hands[-1].hand_id}
        )[0]
        == 200
    )
    assert s.state()["match"] == state["match"]
    assert _req(server, "POST", "/api/new", settings)[0] == 200
    fresh = _wait(server.session, lambda state: state["turn"] is not None)
    assert fresh["session"]["id"] != s.id
    assert [row["chips"] for row in fresh["match"]["stacks"]] == [200, 200]


@pytest.mark.parametrize("short", [1, 2, 3, 5, 199])
def test_computed_opponent_can_play_uneven_match_stacks(short):
    for hero, villain, button in ((short, 400 - short, 0), (400 - short, short, 1)):
        name, model, label = holdem.opponents("model", 1, seed=5, engine="none")[0]
        assert label["kind"] == "computed"
        sim = TableSimulator(
            holdem.table(2),
            [SeatedPlayer(0, "you", CallingAgent()), SeatedPlayer(1, name, model)],
            seed=98,
            starting_stack={0: hero, 1: villain},
            button_seat=button,
        )
        hand = sim.play_hand()
        assert sum(hand.net_results().values()) == 0


def test_deleting_the_only_pushfold_hand_updates_the_fit(cache_dir):
    s = Session(
        Settings.parse({"mode": "pushfold", "fresh": True, "seed": 4}), DataDir(cache_dir), **KW
    )
    try:
        _play(s, 1, lambda _: {"action": "fold"})
        s.delete_hand(s.log[0]["hand_id"])
        before = s.state()
        assert before["results"]["hands"] == 0
        assert before["last_hand"] is None
        assert before["next_hand_number"] == 2
        assert s.model.history == []
        assert len(s.model.timeline) == 1
        s.next_hand()
        _play(s, 1, lambda _: {"action": "fold"})
        assert s.log[0]["number"] == 2
    finally:
        s.end()


def test_server_binds_loopback_only(cache_dir):
    with pytest.raises(ValueError, match="binds 127"):
        PlayServer(0, DataDir(cache_dir), host="0.0.0.0")
    srv = PlayServer(0, DataDir(cache_dir))
    try:
        assert srv.server_address[0] == "127.0.0.1"
    finally:
        srv.server_close()


def test_static_files_and_headers(server):
    status, body, res = _req(server, "GET", "/")
    assert status == 200
    assert b'<script src="/app.js">' in body
    assert "default-src 'none'" in res.getheader("Content-Security-Policy")
    for path in ("/app.js", "/app.css"):
        status, body, _ = _req(server, "GET", path)
        assert status == 200
        assert b"http://" not in body
        assert b"https://" not in body
    assert _req(server, "GET", "/../poker_lab/play/server.py")[0] == 404
    assert _req(server, "GET", "/static/app.js")[0] == 404
    assert _req(server, "GET", "/", headers={"Host": "evil.example:80"})[0] == 403


def test_optional_launch_token(tmp_path):
    srv = PlayServer(0, DataDir(tmp_path), require_token=True)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        assert srv.launch_token
        assert srv.launch_token.encode() not in _req(srv, "GET", "/")[1]
        for token in ("", "wrong", srv.launch_token):
            headers = {"X-Play-Token": token}
            allowed = token == srv.launch_token
            assert _req(srv, "GET", "/api/state", headers=headers)[0] == (200 if allowed else 403)
            assert _req(srv, "GET", "/api/options", headers=headers)[0] == (200 if allowed else 403)
            assert _req(srv, "POST", "/api/end", {}, headers=headers)[0] == (
                409 if allowed else 403
            )
    finally:
        srv.shutdown()
        srv.server_close()


def test_post_validation(server):
    port = server.server_address[1]
    good = {"mode": "pushfold", "stack_bb": 10, "seed": 1}
    assert _req(server, "POST", "/api/new", good, ctype="text/plain")[0] == 415
    assert _req(server, "POST", "/api/new", raw=b"{not json")[0] == 400
    assert _req(server, "POST", "/api/new", raw=b"\xff\xfe")[0] == 400
    assert _req(server, "POST", "/api/new", raw=b" " * 5000)[0] == 413
    assert _req(server, "POST", "/api/new", raw=b"[" * 4000)[0] == 400  # too deep for json
    assert _req(server, "POST", "/api/new", {"mode": "holdem", "engine": [1]})[0] == 400
    assert _req(server, "POST", "/api/new", {"mode": "pushfold", "stack_bb": "10"})[0] == 400
    assert _req(server, "POST", "/api/new", {"mode": "pushfold", "x": 1})[0] == 400
    evil = {"Origin": "http://evil.example"}
    assert _req(server, "POST", "/api/new", good, headers=evil)[0] == 403
    cross = {"Sec-Fetch-Site": "cross-site"}
    assert _req(server, "POST", "/api/new", good, headers=cross)[0] == 403
    assert _req(server, "POST", "/api/new", good, headers={"Host": "evil.example"})[0] == 403
    assert _req(server, "POST", "/api/act", {"token": 1, "action": "fold"})[0] == 409  # no session
    assert _req(server, "POST", "/api/nope", {})[0] == 404
    same = {"Origin": f"http://localhost:{port}", "Host": f"localhost:{port}"}
    status, st, _ = _req(server, "POST", "/api/new", good, headers=same)
    assert status == 200
    assert st["session"]["status"] in ("preparing", "ready", "playing")
    session = server.session
    st = _wait(session, lambda x: x["turn"] or x["session"]["status"] == "hand_over")
    if st["turn"]:
        token = st["turn"]["token"]
        for bad in (
            {"token": token, "action": "shove"},
            {"token": str(token), "action": "fold"},
            {"token": token, "action": "fold", "amount": 5},
            {"token": token, "action": "raise"},
            {"token": token, "action": "raise", "amount": True},
            {"token": token, "action": "fold", "why": "x"},
            [token, "fold"],
        ):
            assert _req(server, "POST", "/api/act", bad)[0] == 400, bad
        assert _req(server, "POST", "/api/act", {"token": token + 7, "action": "fold"})[0] == 409
        assert _req(server, "POST", "/api/next", {})[0] == 409  # mid-hand
        assert _req(server, "POST", "/api/act", {"token": token, "action": "fold"})[0] == 200
    assert _req(server, "POST", "/api/read", {"on": 1})[0] == 400
    assert _req(server, "POST", "/api/read", {"on": True, "x": 0})[0] == 400
    status, st, _ = _req(server, "POST", "/api/read", {"on": True})
    assert status == 200
    assert st["session"]["read_on"] is True
    assert _req(server, "POST", "/api/end", {"now": True})[0] == 400
    status, st, _ = _req(server, "POST", "/api/end", {})
    assert status == 200
    assert st["report"]["session_id"] == session.id
    assert _req(server, "POST", "/api/next", {})[0] == 409  # ended


# ---------------------------------------------------------------------------- robustness


def test_corrupt_cache_is_a_miss_and_writes_are_atomic(tmp_path):
    data = DataDir(tmp_path)
    (data.cache / "x.json").write_text('{"10": {"stab', encoding="utf-8")  # cut short
    assert data.read_cache("x.json") is None
    data.write_cache("x.json", {"a": 1})
    assert data.read_cache("x.json") == {"a": 1}
    assert [p.name for p in data.cache.iterdir()] == ["x.json"]  # no temporary file left


def test_a_truncated_hands_file_skips_the_bad_line(thresholds, tmp_path):
    _, hands = _pf_hands(thresholds, n=3, seed=11)
    data = DataDir(tmp_path)
    sid = "pf-20261110-120000-abcd"
    for h in hands:
        data.append_hand(sid, h)
    path = data.hands_path(sid)
    text = path.read_text(encoding="utf-8")
    path.write_text(text + text.splitlines()[0][:40], encoding="utf-8")  # a crash mid-write
    got = list(data.earlier_hands("pf"))
    assert [h.hand_id for h in got] == [h.hand_id for h in hands]
    assert data.skipped_lines == 1


def test_a_failed_report_write_still_ends_the_session(cache_dir, monkeypatch):
    data = DataDir(cache_dir)
    s = Session(Settings.parse({"mode": "pushfold", "stack_bb": 10, "seed": 12}), data, **KW)
    st = _wait(s, lambda x: x["turn"] or x["session"]["status"] == "hand_over")
    if st["turn"]:
        s.submit({"token": st["turn"]["token"], "action": "fold"})
        _wait(s, lambda x: x["session"]["status"] == "hand_over")

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(data, "write_report", broken)
    report = s.end()
    assert "disk full" in report["report_error"]
    assert s.state()["session"]["status"] == "ended"
    assert s.end() is report  # idempotent


def test_ending_during_a_slow_setup_does_not_freeze(cache_dir, monkeypatch):
    release = threading.Event()
    real = holdem.training_rows

    def slow(cfg, cache=None):  # stands in for the first-time bot league, which cannot stop
        release.wait(30)
        return real(cfg, cache)

    monkeypatch.setattr(holdem, "training_rows", slow)
    srv = PlayServer(0, DataDir(cache_dir), **KW)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        good = {"mode": "holdem", "players": 2, "seed": 1}
        assert _req(srv, "POST", "/api/new", good)[0] == 200
        first = srv.session
        t0 = time.time()
        status, st, _ = _req(srv, "POST", "/api/new", good)  # replaces it mid-setup
        assert status == 200
        assert st["session"]["status"] == "preparing"
        status, st, _ = _req(srv, "POST", "/api/end", {})
        assert status == 200
        assert st["session"]["status"] == "ended"
        assert time.time() - t0 < 15  # two ends, each waiting at most 5 s
        assert first.report is not None
        assert any("still busy" in n for n in first.report["notes"])
    finally:
        release.set()
        srv.shutdown()
        srv.server_close()
    first.thread.join(30)
    assert not first.thread.is_alive()  # it stopped at its next check


def test_a_stale_token_is_refused_before_the_move_is_judged(cache_dir):
    s = Session(
        Settings.parse({"mode": "pushfold", "stack_bb": 10, "seed": 13}), DataDir(cache_dir), **KW
    )
    st = _wait(s, lambda x: x["turn"] or x["session"]["status"] == "hand_over")
    while not st["turn"]:
        s.next_hand()
        st = _wait(s, lambda x: x["turn"] or x["session"]["status"] == "hand_over")
    with pytest.raises(StaleDecision):
        s.submit({"token": st["turn"]["token"] - 1, "action": "shove"})
    s.end()


def test_get_errors_answer_500_and_stalled_bodies_time_out(server, monkeypatch):
    class Broken:
        def state(self):
            raise RuntimeError("boom")

        def end(self):
            return None

    server.session = Broken()
    status, body, _ = _req(server, "GET", "/api/state")
    assert status == 500
    assert "boom" in body["error"]
    server.session = None
    monkeypatch.setattr(Handler, "timeout", 0.5)
    port = server.server_address[1]
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(
            f"POST /api/new HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            "Content-Type: application/json\r\nContent-Length: 20\r\n\r\n".encode()
        )  # ...and the body never comes
        t0 = time.time()
        reply = sock.recv(4096)
    assert time.time() - t0 < 5
    assert reply == b"" or b" 500 " in reply.split(b"\r\n", 1)[0]
