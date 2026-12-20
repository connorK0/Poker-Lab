"""Development runner: a second round of training for the betting network.

Round 1 (Steps 63 and 64) labeled each decision with a pot-odds player finishing the hand,
so it valued one deviation from pot odds. Here the round-1 network finishes the hand, which
makes each label the value of one deviation from the network itself: one step of policy
iteration. Half of the labeled decisions come from hands the network plays and half from
hands pot odds plays, so the new network also sees decisions its predecessor avoids. Where
the network does not reach a street in 500 hands, pot odds plays those hands too.

Two networks train on the same labels. ``round2`` sees the round-1 features. ``hybrid`` also
sees the computed opponent's mean look-ahead gain for each action and its spread over the
policy bank, so it learns a correction to that player.

``risk`` and ``hybrid_risk`` are the same two networks trained to value risk (added post hoc:
on seed 99 the first two won more chips per hand but fewer matches, through all-ins that
earned nothing against tight opponents). The replays are the same; each result x in bb scores
x - RISK * x^2, with the expected x adjusted for all-ins and the square taken from the actual
result. In the diffusion approximation a player with mean m and variance v per hand wins a
match more often the larger m / v is, and improving m / v means improving m - (m*/v*) v around
the current m*/v*. That ratio was 0.004 to 0.005 for every player on seed 99 at 100 bb.

Each player then makes every decision against new opponents: chips per hand on shared
decks, stack splits and seats, and whole matches from 100 bb. Opponents are the independent
units.

Development, 120 play opponents per seed (seed 98 first). The chip-trained networks gained
over the computed opponent in bb per hand (round2 +1.09 [+0.78, +1.39] and +1.24 [+0.88,
+1.59]) but won fewer matches (seed 99, 20 matches per opponent: -0.076 [-0.104, -0.049]),
through all-ins against tight opponents that earned nothing. The risk-trained networks, with 20
matches per opponent, won more: ``risk`` +0.137 [+0.118, +0.156] and +0.129 [+0.108, +0.151],
``hybrid_risk`` +0.115 [+0.095, +0.136] and +0.100 [+0.080, +0.120], with bb per hand
-0.02 [-0.20, +0.16] and +0.05 [-0.13, +0.23] (``risk``), +0.29 [+0.12, +0.45] and +0.30
[+0.12, +0.48] (``hybrid_risk``). The risk label, its weight 0.004 and the 20 matches were
chosen post hoc, after seed 99's chip-trained results; all are frozen from here on.

Registered for seed 2026, once, in the full configuration. Round 1 is the registered scaled
network (Step 64, SHA-256 below); everything else is as in development. Primary player:
``risk`` (no look-ahead; about 33 ms per decision at the 95th percentile, against about 105 ms
for the computed opponent). Opponents are the units; 95% t intervals.
R1. Match wins, risk minus computed: lower bound above 0 (predicted about +0.13).
R2. bb per hand, risk minus computed: lower bound above -0.25, a non-inferiority margin
    (predicted about 0).
The network advances to full-match qualification only if R1 and R2 both hold.
Secondary, reported with no decision attached: hybrid_risk minus computed in wins (predicted
about +0.11, lower bound above 0) and in bb per hand (about +0.3, lower bound above 0); risk
minus round2 and hybrid_risk minus hybrid in wins (both about +0.15); wins per archetype; capped
matches. Limits: the opponents are parametric bots of the family the networks train against,
stacks start at 100 bb, and a match capped at 400 hands goes to the chip leader.

Run with ``python -m experiments.holdem_betting_round2 --seed 98 --network <npz> --out <json>``
for development, and ``--seed 2026 --network <registered scaled network.npz>`` for the
registered run, which writes to ``experiments/results/phase3/holdem_betting_risk/``.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.common import RESULTS_ROOT, derive_seeds, positive_int, run_metadata, save_json
from experiments.holdem_betting_model import (
    HEADS,
    MIN_BB,
    TOTAL_BB,
    Job,
    computed_values,
    evaluate,
    features,
    head_targets,
    heads_of,
    menu,
    paired_gains,
    practice_engine,
)
from experiments.holdem_betting_scaled import forward, train_ensemble
from experiments.holdem_label_stability import replay_values
from experiments.holdem_value_audit import (
    EQUITY_SAMPLES,
    HERO,
    LBR,
    REFERENCE,
    TABLE,
    VILLAIN,
    interval,
    opponent,
    pot_odds,
    table,
)
from poker_lab.bots import ARCHETYPES, sample_params
from poker_lab.bots.params import BotParams
from poker_lab.engine.agent import Agent
from poker_lab.exploit.lbr.agent import LocalBestResponse
from poker_lab.exploit.lbr.equity import EquityCache
from poker_lab.exploit.lbr.match import lbr_result
from poker_lab.exploit.lbr.models import ParametricBotModel
from poker_lab.schema import FULL_DECK
from poker_lab.strategy.baselines import PotOddsStrategy

SALT = 9815
RISK = 0.004  # per bb
ROUND1_SHA256 = "aa4f686534c04de26be965c33eb4e531f1baa42377eb15ffa1ac3d333b8fc845"  # Step 64
REGISTERED = RESULTS_ROOT / "phase3" / "holdem_betting_risk" / "report.json"
WIDTH = 64
START_BB, HAND_CAP = 100, 400
PLANS = {  # opponents per archetype and decisions (train, val) or decks (play)
    # pairs: match decks per opponent, each played from both seats
    "full": {"train": (32, 60), "val": (4, 60), "play": (24, 100), "pairs": 10, "draws": 32},
    "quick": {"train": (1, 4), "val": (1, 4), "play": (1, 4), "pairs": 1, "draws": 8},
}
PLAYERS = ("round1", "round2", "hybrid", "risk", "hybrid_risk", "computed", "pot_odds")
GAPS = (
    ("round2", "computed"),
    ("hybrid", "computed"),
    ("round1", "computed"),
    ("round2", "round1"),
    ("hybrid", "round2"),
    ("round2", "pot_odds"),
    ("risk", "computed"),
    ("hybrid_risk", "computed"),
    ("risk", "round2"),
    ("hybrid_risk", "hybrid"),
)


def look_ahead(engine, view):
    """The computed opponent's gain over check or call per head: bank mean, then spread."""
    baseline = PotOddsStrategy(seed=0).action_distribution(view)
    actions, values = computed_values(engine, baseline, view)
    gains = (values - values[:, [actions.index(REFERENCE)]]) / TABLE.big_blind
    weights = np.asarray(engine.weights) / np.sum(engine.weights)
    mean = weights @ gains
    spread = np.sqrt(weights @ (gains - mean) ** 2)
    allowed = menu(view, None)
    out = np.zeros(2 * len(HEADS), dtype=np.float32)
    for i, action in enumerate(actions):
        if action in allowed:
            for name in heads_of(view, action):
                out[HEADS.index(name)] = mean[i]
                out[len(HEADS) + HEADS.index(name)] = spread[i]
    return np.sign(out) * np.log1p(np.abs(out))


class NetworkAgent(Agent):
    """The network's best menu action, or pot odds where no raise is legal.

    It keeps nothing from one hand to the next. A hybrid's look-ahead engine is rebuilt
    whenever the hand id changes or the action restarts, because it tracks ranges by hand id.
    """

    def __init__(self, arrays, seed, *, hybrid=False):
        self.arrays, self.hybrid = arrays, hybrid
        self.fallback = pot_odds(seed)
        self.menu = LocalBestResponse(None, LBR)  # only its candidate list is used
        self.equity = EquityCache(flop_sample=LBR.flop_sample)  # keyed by cards, not hands
        self.engine, self.seen = None, None

    def inputs(self, view):
        x = features(view, self.equity)
        if not self.hybrid:
            return x
        pub = view.public
        same_hand = (
            self.seen is not None
            and self.seen[0] == (pub.hand_id, view.hole_cards)
            and pub.actions[: len(self.seen[1])] == self.seen[1]
        )
        if not same_hand:
            self.engine = practice_engine()
        self.seen = ((pub.hand_id, view.hole_cards), pub.actions)
        return np.concatenate([x, look_ahead(self.engine, view)])

    def act(self, view, rng):
        if not view.legal.can_bet_or_raise:
            return self.fallback.act(view, rng)
        prediction = forward(self.arrays, self.inputs(view)[None, :])[0]
        best, choice = 0.0, REFERENCE
        for action in self.menu.candidates(view):
            names = heads_of(view, action)
            if names:
                value = float(np.mean([prediction[HEADS.index(n)] for n in names]))
                if value > best:
                    best, choice = value, action
        return choice


def source_player(arrays, seed):
    """The hero who reaches a labeled decision: the network or pot odds, equally often."""
    return NetworkAgent(arrays, seed) if seed % 2 else pot_odds(seed)


def label_round2(spot, truth, draws, seed, *, arrays):
    """Mean gain of each action over check or call when the network finishes the hand, and the
    same gain with each result x scored x - RISK * x^2."""
    actions = menu(spot, truth)
    finish = functools.partial(NetworkAgent, arrays)
    results = replay_values(spot, truth, actions, draws, seed, hero=finish)
    heads = [heads_of(spot, a) for a in actions]
    target, mask = head_targets(heads, paired_gains(results["allin_ev"], actions).mean(axis=0))
    utility = results["allin_ev"] - RISK * results["raw"] ** 2
    risk_target, _ = head_targets(heads, paired_gains(utility, actions).mean(axis=0))
    return {
        "target": target,
        "risk_target": risk_target,
        "mask": mask,
        "look_ahead": look_ahead(practice_engine(), spot),
    }


def build(name, networks, seed):
    if name == "pot_odds":
        return pot_odds(seed)
    if name == "computed":
        return practice_engine()
    return NetworkAgent(networks[name], seed, hybrid=name.startswith("hybrid"))


class Timed(Agent):
    def __init__(self, agent):
        self.agent, self.ms = agent, []

    def act(self, view, rng):
        start = time.perf_counter()
        decision = self.agent.act(view, rng)
        self.ms.append(1000 * (time.perf_counter() - start))
        return decision


def play_hands(hero, truth, seed, decks):
    """Mean all-in-adjusted bb per hand, each deck and stack split played from both seats."""
    bb, total = TABLE.big_blind, 0.0
    splits = np.random.default_rng(seed).integers(MIN_BB, TOTAL_BB - MIN_BB + 1, size=decks)
    for button in (0, 1):
        sim = table(hero, opponent(truth), seed, button=button)
        sim.prefix = f"b{button}-"  # the computed player tracks ranges by hand id
        for hand_seed, hero_bb in zip(derive_seeds(seed, decks), splits, strict=True):
            sim.stacks.update({HERO: int(hero_bb) * bb, VILLAIN: (TOTAL_BB - int(hero_bb)) * bb})
            sim.button = button
            sim.rng = random.Random(hand_seed)
            deck = list(FULL_DECK)
            random.Random(hand_seed + 1).shuffle(deck)
            total += lbr_result(sim.play_hand(deck=deck), HERO, salt=hand_seed)[1] / bb
    return total / (2 * decks)


def play_match(hero, truth, seed, button):
    """One match from equal stacks: (win, hands, capped); a capped match goes to the leader."""
    stack = START_BB * TABLE.big_blind
    sim = table(
        hero, opponent(truth), seed, button=button, starting_stacks={HERO: stack, VILLAIN: stack}
    )
    decks = random.Random(seed)
    for n in range(1, HAND_CAP + 1):
        deck = list(FULL_DECK)
        decks.shuffle(deck)
        hand = sim.play_hand(deck=deck)
        net = hand.net_results()
        sim.stacks.update({s.seat: s.starting_stack + net[s.seat] for s in hand.seats})
        if sum(sim.stacks.values()) != 2 * stack:
            raise AssertionError(f"chips not conserved: {sim.stacks}")
        if 0 in sim.stacks.values():
            return float(sim.stacks[HERO] > 0), n, False
    return float(0.5 * (1 + np.sign(sim.stacks[HERO] - stack))), HAND_CAP, True


def play_opponent(job, networks, pairs):
    """Every player against one opponent, on the same hands and the same match decks."""
    archetype, params, seed, decks = job
    truth = ParametricBotModel(params, equity_samples=EQUITY_SAMPLES)
    hand_seed, match_seed, hero_seed = derive_seeds(seed, 3)
    match_seeds = [match_seed, *derive_seeds([match_seed, SALT], pairs - 1)]
    row = {"archetype": archetype, "bb_per_hand": {}, "win": {}, "ms": {}, "capped": {}}
    with threadpool_limits(limits=1):
        for name in PLAYERS:
            hero = Timed(build(name, networks, hero_seed))
            row["bb_per_hand"][name] = play_hands(hero, truth, hand_seed, decks)
            # A new player per match: hand ids restart on every table.
            matches = [
                play_match(build(name, networks, hero_seed), truth, s, button)
                for s in match_seeds
                for button in (0, 1)
            ]
            row["win"][name] = float(np.mean([m[0] for m in matches]))
            row["capped"][name] = sum(m[2] for m in matches)
            row["ms"][name] = float(np.percentile(hero.ms, 95))
    return row


def draw_opponents(seed, role, per_archetype) -> list[tuple[str, BotParams, int]]:
    pop_seed, job_seed = derive_seeds([seed, SALT, ("train", "val", "play").index(role)], 2)
    rng = np.random.default_rng(pop_seed)
    archetypes = tuple(ARCHETYPES) * per_archetype
    seeds = derive_seeds(job_seed, len(archetypes))
    return [(str(a), sample_params(a, rng), s) for a, s in zip(archetypes, seeds, strict=True)]


def label_rows(seed, arrays, plan, workers):
    jobs = [
        Job(role, name, params, s, plan[role][1], plan["draws"])
        for role in ("train", "val")
        for name, params, s in draw_opponents(seed, role, plan[role][0])
    ]
    work = functools.partial(
        evaluate,
        label=functools.partial(label_round2, arrays=arrays),
        source=functools.partial(source_player, arrays),
    )
    rows = {"train": [], "val": []}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(work, jobs), 1):
            rows[result["role"]] += result["rows"]
            print(f"Labeled opponent {i}/{len(jobs)}", flush=True)
    return rows


def with_look_ahead(rows):
    return [{**r, "x": np.concatenate([r["x"], r["look_ahead"]])} for r in rows]


def for_risk(rows):
    return [{**r, "target": r["risk_target"]} for r in rows]


def summarize(played):
    out = {}
    for metric in ("bb_per_hand", "win"):
        values = {p: [r[metric][p] for r in played] for p in PLAYERS}
        out[metric] = {
            "players": {p: interval(v) for p, v in values.items()},
            "gaps": {
                f"{a}_minus_{b}": interval(np.subtract(values[a], values[b])) for a, b in GAPS
            },
        }
    return out


def run(seed, network, workers, mode, out):
    plan = PLANS[mode]
    with np.load(network, allow_pickle=False) as z:
        networks = {"round1": {k: z[k] for k in z.files}}
    start = time.perf_counter()
    rows = label_rows(seed, networks["round1"], plan, workers)
    labeled = time.perf_counter()
    fits = {}
    sets = {"round2": rows, "hybrid": {k: with_look_ahead(r) for k, r in rows.items()}}
    sets["risk"] = {k: for_risk(r) for k, r in sets["round2"].items()}
    sets["hybrid_risk"] = {k: for_risk(r) for k, r in sets["hybrid"].items()}
    for name, data in sets.items():
        train, val = data["train"], data["val"]
        networks[name], fits[name] = train_ensemble(train, val, seed, WIDTH)
        np.savez_compressed(out.parent / f"{name}.npz", **networks[name])
    np.savez_compressed(
        out.parent / "rows.npz",
        **{
            f"{role}_{k}": np.stack([r[k] for r in rs])
            for role, rs in rows.items()
            for k in ("x", "look_ahead", "target", "risk_target", "mask")
        },
    )
    jobs = [(*o, plan["play"][1]) for o in draw_opponents(seed, "play", plan["play"][0])]
    played = []
    play = functools.partial(play_opponent, networks=networks, pairs=plan["pairs"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(play, jobs):
            played.append(row)
            print(f"Played opponent {len(played)}/{len(jobs)}", flush=True)
    return {
        "metadata": run_metadata(seed, {"workers": workers, "mode": mode, "plan": plan}),
        "label_seconds": labeled - start,
        "play_seconds": time.perf_counter() - labeled,
        "fits": fits,
        "summary": summarize(played),
        "played": played,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=(98, 99, 2026))
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--workers", type=positive_int, default=4)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.seed == 2026:
        if args.quick:
            parser.error("the registered seed requires the full configuration")
        if hashlib.sha256(args.network.read_bytes()).hexdigest() != ROUND1_SHA256:
            parser.error("the registered run starts from the Step 64 network")
        args.out = args.out or REGISTERED
        if args.out.exists():
            parser.error("the registered result already exists")
    elif args.out is None:
        parser.error("provide --out for development results")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "quick" if args.quick else "full"
    report = run(args.seed, args.network, args.workers, mode, args.out)
    for metric, cell in report["summary"].items():
        for name, c in {**cell["players"], **cell["gaps"]}.items():
            bounds = f"[{c['lower']:+.3f}, {c['upper']:+.3f}]"
            print(f"{metric:12}{name:24}{c['estimate']:+.3f} {bounds}")
    print(f"Saved {save_json(report, args.out)}", flush=True)


if __name__ == "__main__":
    main()
