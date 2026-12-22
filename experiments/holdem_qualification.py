"""Development runner: full-match qualification of the risk-adjusted betting network.

Step 65 registered that the risk network wins more matches than the computed opponent against
new stationary opponents of the bots' own family. Before the network replaces the computed
opponent on the practice page, this runner asks three more questions in whole matches from
100 bb, chips carried until bust-out or a 400-hand cap (a capped match goes to the chip leader):

* stationary: a new stream of parametric opponents, shared with no earlier study, to repeat
  Step 65's comparison on matches alone;
* adapting: opponents that switch policy when the hero is aggressive (an aggressive style, a
  maniac or loose-aggressive draw, turns into a passive one, a calling station or tight-aggressive
  draw), the kind of opponent a stationary study cannot show;
* duels: the players against each other on shared decks, each deck played from both seats, so
  the network meets opponents outside the bots' family.

Every player also logs its decisions by street and effective stack: how often it raises, moves
all-in, folds, and hands the decision to pot odds because no raise is legal.

Players: ``risk`` (the network), ``computed`` (the practice page's opponent) and ``pot_odds``.
Opponents are the units for the cohorts and deck pairs for the duels; 95% t intervals.

Development only (seeds 98 and 99, each with the risk network its own development run trained).
A registered version needs the owner's approval first.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.common import (
    RESULTS_ROOT,
    derive_seeds,
    positive_int,
    run_metadata,
    save_json,
)
from experiments.holdem_betting_model import practice_engine
from experiments.holdem_betting_round2 import HAND_CAP, START_BB, NetworkAgent
from experiments.holdem_value_audit import (
    EQUITY_SAMPLES,
    HERO,
    TABLE,
    VILLAIN,
    interval,
    opponent,
    pot_odds,
    table,
)
from poker_lab.bots import ARCHETYPES, Archetype, sample_params
from poker_lab.bots.adaptive_holdem import AdaptiveHoldemBot
from poker_lab.engine.agent import Agent, DecisionKind
from poker_lab.exploit.lbr.models import ParametricBotModel
from poker_lab.schema import FULL_DECK

SALT = 2412
REGISTERED = RESULTS_ROOT / "phase3" / "holdem_qualification" / "report.json"
RISK_SHA256 = "8ab9572bdcb14f37b3adb72372448d223b0c98f3277ece99539d43591bfb1639"
PLAYERS = ("risk", "computed", "pot_odds")
GAPS = (("risk", "computed"), ("risk", "pot_odds"), ("computed", "pot_odds"))
DUELS = GAPS  # first player sits at HERO in the first match of each pair
ADAPTIVE_PAIRS = ((Archetype.MANIAC, Archetype.CALLING_STATION), (Archetype.LAG, Archetype.TAG))
DEPTHS = ((10, "<10"), (25, "10-25"), (50, "25-50"), (100, "50-100"), (float("inf"), "100+"))
COUNTS = ("decisions", "no_raise", "raises", "all_in", "folds")
PLANS = {  # opponents per archetype or adaptive pair, match decks per opponent, duel decks
    "full": {"stationary": 24, "adapting": 60, "pairs": 10, "duels": 400, "chunk": 10},
    "small": {"stationary": 4, "adapting": 10, "pairs": 2, "duels": 60, "chunk": 5},
    "quick": {"stationary": 1, "adapting": 1, "pairs": 1, "duels": 2, "chunk": 1},
}


def depth(view) -> str:
    pub = view.public
    live = [s + b for s, b, f in zip(pub.stacks, pub.street_bets, pub.folded, strict=True) if not f]
    bb = min(live) / pub.table.big_blind
    return next(label for limit, label in DEPTHS if bb < limit)


class Logged(Agent):
    """Count each decision by street and effective stack; pass completed hands through."""

    def __init__(self, agent, counts):
        self.agent, self.counts = agent, counts

    def act(self, view, rng):
        decision = self.agent.act(view, rng)
        row = self.counts[f"{view.public.street.name.lower()}|{depth(view)}"]
        legal = view.legal
        row[0] += 1
        row[1] += not legal.can_bet_or_raise
        if decision.kind is DecisionKind.BET_RAISE:
            row[2] += 1
            row[3] += decision.to_amount == legal.max_raise_to
        row[4] += decision.kind is DecisionKind.FOLD
        return decision

    def hand_completed(self, hand):
        self.agent.hand_completed(hand)


def new_counts():
    return defaultdict(lambda: [0] * len(COUNTS))


def build(name, network, seed):
    if name == "pot_odds":
        return pot_odds(seed)
    if name == "computed":
        return practice_engine()
    return NetworkAgent(network, seed)


def play_match(hero, villain, seed, button):
    """(hero wins, hands, capped) for one match from equal stacks."""
    stack = START_BB * TABLE.big_blind
    sim = table(hero, villain, seed, button=button, starting_stacks={HERO: stack, VILLAIN: stack})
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


def bot(params):
    return opponent(ParametricBotModel(params, equity_samples=EQUITY_SAMPLES))


def villain_factory(kind, params):
    if kind == "stationary":
        return lambda: bot(params[0])
    return lambda: AdaptiveHoldemBot(bot(params[0]), bot(params[1]), "hero")


def match_seeds(seed, pairs):
    return [seed, *derive_seeds([seed, SALT], pairs - 1)]


def play_opponent(job, network, pairs):
    """Every player against one opponent on the same match decks, from both seats."""
    cohort, label, params, seed = job
    villain = villain_factory(cohort, params)
    hero_seed, deck_seed = derive_seeds(seed, 2)
    row = {"cohort": cohort, "label": label, "win": {}, "hands": {}, "capped": {}, "ms": {}}
    row["counts"], row["switches"] = {}, {}
    with threadpool_limits(limits=1):
        for name in PLAYERS:
            counts, results, ms, switches = new_counts(), [], [], []
            for s in match_seeds(deck_seed, pairs):
                for button in (0, 1):
                    # New players per match: hand ids restart on every table.
                    hero = Timed(Logged(build(name, network, hero_seed), counts), ms)
                    opp = villain()
                    results.append(play_match(hero, opp, s, button))
                    switches.append(getattr(opp, "switches", 0))
            row["win"][name] = float(np.mean([r[0] for r in results]))
            row["hands"][name] = float(np.mean([r[1] for r in results]))
            row["capped"][name] = int(sum(r[2] for r in results))
            row["ms"][name] = float(np.percentile(ms, 95))
            row["counts"][name] = dict(counts)
            row["switches"][name] = float(np.mean(switches))
    return row


def play_duels(job, network):
    """Each pairing on each deck from both seats: the first player's mean wins per deck."""
    seeds = job
    out = {f"{a}_vs_{b}": [] for a, b in DUELS}
    capped = dict.fromkeys(out, 0)
    with threadpool_limits(limits=1):
        for seed in seeds:
            hero_seed, villain_seed = derive_seeds([seed, SALT], 2)
            for a, b in DUELS:
                wins = []
                for button in (0, 1):
                    first = build(a, network, hero_seed)
                    second = build(b, network, villain_seed)
                    win, _, cap = play_match(first, second, seed, button)
                    wins.append(win)
                    capped[f"{a}_vs_{b}"] += int(cap)
                out[f"{a}_vs_{b}"].append(float(np.mean(wins)))
    return {"wins": out, "capped": capped}


class Timed(Agent):
    def __init__(self, agent, ms):
        self.agent, self.ms = agent, ms

    def act(self, view, rng):
        start = time.perf_counter()
        decision = self.agent.act(view, rng)
        self.ms.append(1000 * (time.perf_counter() - start))
        return decision

    def hand_completed(self, hand):
        self.agent.hand_completed(hand)


def draw_cohort(seed, cohort, per):
    pop_seed, job_seed = derive_seeds([seed, SALT, ("stationary", "adapting").index(cohort)], 2)
    rng = np.random.default_rng(pop_seed)
    if cohort == "stationary":
        groups = [(str(a), (a,)) for a in ARCHETYPES] * per
    else:
        groups = [(f"{a}_to_{b}", (a, b)) for a, b in ADAPTIVE_PAIRS] * per
    seeds = derive_seeds(job_seed, len(groups))
    return [
        (cohort, label, tuple(sample_params(a, rng) for a in kinds), s)
        for (label, kinds), s in zip(groups, seeds, strict=True)
    ]


def summarize_cohort(rows):
    values = {p: [r["win"][p] for r in rows] for p in PLAYERS}
    labels = list(dict.fromkeys(r["label"] for r in rows))
    return {
        "players": {p: interval(v) for p, v in values.items()},
        "gaps": {f"{a}_minus_{b}": interval(np.subtract(values[a], values[b])) for a, b in GAPS},
        "gap_sd": {
            f"{a}_minus_{b}": float(np.std(np.subtract(values[a], values[b]), ddof=1))
            for a, b in GAPS
        },
        "by_label": {
            lab: {
                p: float(np.mean([r["win"][p] for r in rows if r["label"] == lab])) for p in PLAYERS
            }
            for lab in labels
        },
        "hands": {p: float(np.mean([r["hands"][p] for r in rows])) for p in PLAYERS},
        "capped": {p: int(sum(r["capped"][p] for r in rows)) for p in PLAYERS},
        "ms_p95_median": {p: float(np.median([r["ms"][p] for r in rows])) for p in PLAYERS},
        "switches": {p: float(np.mean([r["switches"][p] for r in rows])) for p in PLAYERS},
    }


def pooled_counts(rows):
    """Per player and street|depth: decisions and the share of each kind."""
    out = {}
    for p in PLAYERS:
        total = defaultdict(lambda: np.zeros(len(COUNTS), dtype=np.int64))
        for r in rows:
            for key, c in r["counts"][p].items():
                total[key] += np.asarray(c)
        out[p] = {
            key: {
                "decisions": int(c[0]),
                **{k: float(c[i] / c[0]) for i, k in enumerate(COUNTS) if i},
            }
            for key, c in sorted(total.items())
        }
    return out


def summarize_duels(results):
    wins = {k: [w for r in results for w in r["wins"][k]] for k in results[0]["wins"]}
    return {
        "first_player_share": {k: interval(v) for k, v in wins.items()},
        "share_minus_half": {k: interval(np.subtract(v, 0.5)) for k, v in wins.items()},
        "sd": {k: float(np.std(v, ddof=1)) for k, v in wins.items()},
        "capped": {k: int(sum(r["capped"][k] for r in results)) for k in wins},
        "decks": {k: len(v) for k, v in wins.items()},
    }


def run(seed, network_path, workers, mode):
    plan = PLANS[mode]
    with np.load(network_path, allow_pickle=False) as z:
        network = {k: z[k] for k in z.files}
    start = time.perf_counter()
    jobs = draw_cohort(seed, "stationary", plan["stationary"]) + draw_cohort(
        seed, "adapting", plan["adapting"]
    )
    duel_seeds = derive_seeds([seed, SALT, 2], plan["duels"])
    chunks = [duel_seeds[i : i + plan["chunk"]] for i in range(0, len(duel_seeds), plan["chunk"])]
    rows, duels = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        duel_futures = [pool.submit(play_duels, c, network) for c in chunks]
        play = functools.partial(play_opponent, network=network, pairs=plan["pairs"])
        for row in pool.map(play, jobs):
            rows.append(row)
            print(f"Played opponent {len(rows)}/{len(jobs)}", flush=True)
        for i, f in enumerate(duel_futures, 1):
            duels.append(f.result())
            print(f"Duel chunk {i}/{len(chunks)}", flush=True)
    return {
        "metadata": run_metadata(seed, {"workers": workers, "mode": mode, "plan": plan}),
        "network_sha256": hashlib.sha256(Path(network_path).read_bytes()).hexdigest(),
        "seconds": time.perf_counter() - start,
        "cohorts": {
            c: summarize_cohort([r for r in rows if r["cohort"] == c])
            for c in ("stationary", "adapting")
        },
        "duels": summarize_duels(duels),
        "decisions": {
            c: pooled_counts([r for r in rows if r["cohort"] == c])
            for c in ("stationary", "adapting")
        },
        "played": rows,
    }


def decide(report):
    """The registered questions Q1-Q4; the network qualifies only if all four hold."""
    gaps = {c: report["cohorts"][c]["gaps"]["risk_minus_computed"] for c in report["cohorts"]}
    duels = report["duels"]["share_minus_half"]
    checks = {
        "Q1": gaps["adapting"]["lower"] > 0,
        "Q2": duels["risk_vs_computed"]["lower"] > 0,
        "Q3": duels["risk_vs_pot_odds"]["lower"] > 0,
        "Q4": gaps["stationary"]["lower"] > 0,
    }
    return checks, all(checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=(98, 99, 2026))
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--workers", type=positive_int, default=4)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--small", action="store_true", help="a small development check")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    mode = "quick" if args.quick else "small" if args.small else "full"
    if args.seed == 2026:
        if args.quick:
            parser.error("the registered seed requires the registered configuration")
        if hashlib.sha256(args.network.read_bytes()).hexdigest() != RISK_SHA256:
            parser.error("the registered run uses the Step 65 risk network")
        args.out = args.out or REGISTERED
        if args.out.exists():
            parser.error("the registered result already exists")
        mode = "registered"
    elif args.out is None:
        parser.error("provide --out for development results")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = run(args.seed, args.network, args.workers, mode)
    if mode == "registered":
        checks, qualified = decide(report)
        report["decision"] = {"checks": checks, "qualified": qualified}
        print(f"Decision: {checks}, qualified: {qualified}")
    for cohort, cell in report["cohorts"].items():
        for name, c in {**cell["players"], **cell["gaps"]}.items():
            print(
                f"{cohort:11}{name:22}{c['estimate']:+.3f} [{c['lower']:+.3f}, {c['upper']:+.3f}]"
            )
    for name, c in report["duels"]["share_minus_half"].items():
        print(f"{'duel':11}{name:22}{c['estimate']:+.3f} [{c['lower']:+.3f}, {c['upper']:+.3f}]")
    print(f"Saved {save_json(report, args.out)}", flush=True)


if __name__ == "__main__":
    main()
