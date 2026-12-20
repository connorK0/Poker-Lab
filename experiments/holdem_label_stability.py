"""Measure how stable natural-play action values are as betting-model training labels.

At a hero decision with a legal raise, score fold, check/call, half-pot, pot-size and
all-in where distinct and legal. Draw the opponent's private cards from the exact
conditional range of its known policy, replay the same deck and random seed under every
candidate action, and play the hand out. A label is an action's mean chip gain over
check/call on the same draws. Compute it twice from the same hands: raw, and with any
all-in before the river scored at the hero's equity against the opponent's actual cards.

The registered seed-2026 run draws three independent opponents per archetype. Per
opponent it samples one decision for each street, bet state (free check or facing a bet)
and starting stacks (100/100, 20/180 and 180/20 bb), 24 in all, with 128 independent
draws each. Split each decision's draws into two halves of 64. For n draws per half,
measure reliability (the correlation between the two halves' labels, pooled over one
opponent's decisions and non-reference actions), agreement (how often the halves pick
the same best action) and the held-out gain of the action chosen from n draws, scored on
all 64 draws of the other half. The shortfall at n is the held-out gain at 64 draws minus
the gain at n. Average within opponents before forming 95% t intervals across opponents.

Registered predictions, informed by development seeds 98 and 99, each judged by its
point estimate:
P1. At 16 draws, all-in-adjusted labels are more reliable than raw labels.
P2. At 64 draws, preflop has the least reliable all-in-adjusted labels of the four streets.
P3. At 32 draws, all-in-adjusted labels are less reliable for free checks than when
    facing a bet.
P4. With all-in-adjusted labels, the 16-draw choice falls short of the 64-draw choice by
    more than 0.25 bb.

Decision for the betting-model pilot: use all-in-adjusted labels, because scoring an
all-in at its equity averages over the runout and cannot add variance (development put
its cost at about 1% of labeling time). Use the smallest of 8, 16 and 32 draws whose
all-in-adjusted labels reach a mean reliability of at least 0.8 and whose shortfall has an
upper 95% bound of at most 0.25 bb; otherwise use 64.

Run with ``python -m experiments.holdem_label_stability --seed 2026 --workers 4``.
"""

from __future__ import annotations

import argparse
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.common import RESULTS_ROOT, derive_seeds, positive_int, run_metadata, save_json
from experiments.holdem_value_audit import (
    EQUITY_SAMPLES,
    FLOP_SAMPLE,
    HERO,
    LBR,
    REFERENCE,
    TABLE,
    VILLAIN,
    action_label,
    exact_range,
    interval,
    opponent,
    pot_odds,
    replay_hand,
    sampled_deck,
    table,
)
from poker_lab.bots import ARCHETYPES, sample_params
from poker_lab.bots.params import BotParams
from poker_lab.engine.agent import Agent
from poker_lab.exploit.lbr.agent import LocalBestResponse
from poker_lab.exploit.lbr.equity import EquityCache
from poker_lab.exploit.lbr.match import lbr_result
from poker_lab.exploit.lbr.models import ParametricBotModel
from poker_lab.schema import SeatView, Street

STREETS = (Street.PREFLOP, Street.FLOP, Street.TURN, Street.RIVER)
STARTING_STACKS = ((200, 200), (40, 360), (360, 40))
KINDS = ("raw", "allin_ev")
SUBSETS = (
    "all",
    *(street.value for street in STREETS),
    "free_check",
    "facing_bet",
    *(f"stacks_{a // TABLE.big_blind}_{b // TABLE.big_blind}" for a, b in STARTING_STACKS),
)
SOURCE_HANDS = 2000
RULE_COUNTS = (8, 16, 32)
MIN_RELIABILITY = 0.8
MAX_SHORTFALL = 0.25


class CaptureSpot(Agent):
    """Capture the first hero decision on a street with a legal raise and the given bet state."""

    def __init__(self, seed: int, *, street: Street, facing_bet: bool) -> None:
        self.policy = pot_odds(seed)
        self.street = street
        self.facing_bet = facing_bet
        self.spot: SeatView | None = None

    def act(self, view, rng):
        if (
            self.spot is None
            and view.public.street is self.street
            and view.legal.can_bet_or_raise
            and view.legal.can_fold == self.facing_bet
        ):
            self.spot = view
        return self.policy.act(view, rng)


def replay_values(spot, truth, actions, draws, seed, hero=pot_odds):
    """Each draw's net result in bb for each given action, raw and all-in adjusted.

    ``hero(seed)`` builds the player that finishes the hero's hand.
    """
    equity = EquityCache(flop_sample=FLOP_SAMPLE)
    posterior = exact_range(spot, truth, equity)
    combos = np.random.default_rng(seed).choice(len(posterior), size=draws, p=posterior)
    deck_rng = random.Random(seed)
    results = {kind: np.empty((draws, len(actions))) for kind in KINDS}
    for i, (combo, branch_seed) in enumerate(zip(combos, derive_seeds(seed, draws), strict=True)):
        deck = sampled_deck(spot, combo, deck_rng)
        for j, action in enumerate(actions):
            hand = replay_hand(spot, action, deck, branch_seed, truth, hero=hero)
            for kind, value in zip(KINDS, lbr_result(hand, HERO, salt=branch_seed), strict=True):
                results[kind][i, j] = value / TABLE.big_blind
    return results


def label_draws(spot, truth, draws, seed):
    """Replay the standard candidate actions and name each one."""
    actions = LocalBestResponse(truth, LBR).candidates(spot)
    results = replay_values(spot, truth, actions, draws, seed)
    labels = [action_label(spot, action) for action in actions]
    return labels, actions.index(REFERENCE), results


def stability(results, reference, counts):
    """Split-half statistics for one decision's draws-by-actions table of net results."""
    gains = results - results[:, [reference]]
    middle = len(gains) // 2
    first, second = gains[:middle], gains[middle:]
    out = {}
    for n in counts:
        a, b = first[:n].mean(axis=0), second[:n].mean(axis=0)
        held = (second.mean(axis=0)[np.argmax(a)], first.mean(axis=0)[np.argmax(b)])
        out[str(n)] = {
            "a": np.delete(a, reference).round(4).tolist(),
            "b": np.delete(b, reference).round(4).tolist(),
            "choice_gain": float(np.mean(held)),
            "agree": bool(np.argmax(a) == np.argmax(b)),
        }
    return {
        "mean": gains.mean(axis=0).tolist(),
        "sd": gains.std(axis=0, ddof=1).tolist(),
        "sd_unpaired": results.std(axis=0, ddof=1).tolist(),
        "splits": out,
    }


def member(spot, subset):
    """Whether a decision belongs to a reporting subset: all, its street, bet state or stacks."""
    hero, villain = (stack // TABLE.big_blind for stack in spot["starting_stacks"])
    state = "facing_bet" if spot["facing_bet"] else "free_check"
    return subset in ("all", spot["street"], state, f"stacks_{hero}_{villain}")


def reliability(spots, kind, counts):
    """Correlation of the two halves' labels pooled over one opponent's decisions and actions."""
    out = {}
    for subset in SUBSETS:
        rows = [s for s in spots if member(s, subset)]
        out[subset] = {}
        for n in map(str, counts):
            a = np.concatenate([s[kind]["splits"][n]["a"] for s in rows]) if rows else []
            b = np.concatenate([s[kind]["splits"][n]["b"] for s in rows]) if rows else []
            ok = len(a) > 2 and np.std(a) > 0 and np.std(b) > 0
            out[subset][n] = float(np.corrcoef(a, b)[0, 1]) if ok else None
    return out


@dataclass(frozen=True)
class Job:
    label: str
    params: BotParams
    seed: int
    half: int


def counts_for(half):
    return tuple(2**k for k in range(half.bit_length()) if 2**k <= half)


def evaluate(job: Job):
    truth = ParametricBotModel(job.params, equity_samples=EQUITY_SAMPLES)
    counts = counts_for(job.half)
    strata = [
        (street, stacks, facing_bet)
        for street in STREETS
        for stacks in STARTING_STACKS
        for facing_bet in (False, True)
    ]
    spots, missing, hands, seconds = [], [], 0, 0.0
    with threadpool_limits(limits=1):
        for (street, stacks, facing_bet), seed in zip(
            strata, derive_seeds(job.seed, len(strata)), strict=True
        ):
            source_seed, label_seed = derive_seeds(seed, 2)
            hero = CaptureSpot(source_seed, street=street, facing_bet=facing_bet)
            source = table(
                hero,
                opponent(truth),
                source_seed,
                starting_stacks=dict(zip((HERO, VILLAIN), stacks, strict=True)),
            )
            for _ in range(SOURCE_HANDS):
                source.play_hand()
                if hero.spot is not None:
                    break
            stratum = {"street": street.value, "starting_stacks": list(stacks)}
            if hero.spot is None:
                missing.append({**stratum, "facing_bet": facing_bet})
                continue
            start = time.perf_counter()
            labels, reference, results = label_draws(hero.spot, truth, 2 * job.half, label_seed)
            seconds += time.perf_counter() - start
            hands += results["raw"].size
            spots.append(
                {
                    **stratum,
                    "facing_bet": facing_bet,
                    "pot_bb": hero.spot.public.pot / TABLE.big_blind,
                    "labels": labels,
                    "reference": reference,
                    **{k: stability(results[k], reference, counts) for k in KINDS},
                }
            )
    return {
        "name": job.label,
        "spots": spots,
        "missing": missing,
        "reliability": {k: reliability(spots, k, counts) for k in KINDS},
        "rollout_hands": hands,
        "label_seconds": seconds,
    }


def per_opponent(targets, subset, kind, n, field):
    rows = [[s for s in t["spots"] if member(s, subset)] for t in targets]
    return [float(np.mean([s[kind]["splits"][n][field] for s in spots])) for spots in rows if spots]


def summarize(targets, counts):
    """Opponents are the independent units, including for paired gaps."""
    top = str(counts[-1])
    summary = {}
    for kind in KINDS:
        summary[kind] = {}
        for subset in SUBSETS:
            rel = {
                n: [t["reliability"][kind][subset][n] for t in targets] for n in map(str, counts)
            }
            gain = {n: per_opponent(targets, subset, kind, n, "choice_gain") for n in rel}
            agree = {n: per_opponent(targets, subset, kind, n, "agree") for n in rel}
            summary[kind][subset] = {
                "reliability": {
                    n: interval([r for r in v if r is not None]) for n, v in rel.items()
                },
                "agreement": {n: interval(v) for n, v in agree.items()},
                "choice_gain": {n: interval(v) for n, v in gain.items()},
                "shortfall": {
                    n: interval(np.subtract(gain[top], v)) for n, v in gain.items() if n != top
                },
            }
    summary["allin_ev_minus_raw"] = {
        "reliability": {
            n: interval(
                [
                    t["reliability"]["allin_ev"]["all"][n] - t["reliability"]["raw"]["all"][n]
                    for t in targets
                ]
            )
            for n in map(str, counts)
        }
    }
    summary["noise"] = noise(targets)
    return summary


def noise(targets):
    """Median per-draw SD of paired gains, and its ratio to the unpaired SD, by street."""
    out = {}
    for street in STREETS:
        rows = [s for t in targets for s in t["spots"] if s["street"] == street.value]
        cell = {}
        for kind in KINDS:
            by_label = {}
            for s in rows:
                for i, label in enumerate(s["labels"]):
                    if i != s["reference"]:
                        by_label.setdefault(label, []).append(s[kind]["sd"][i])
            cell[kind] = {k: float(np.median(v)) for k, v in sorted(by_label.items())}
        ratios = [
            s["raw"]["sd"][i] / s["raw"]["sd_unpaired"][i]
            for s in rows
            for i in range(len(s["labels"]))
            if i != s["reference"] and s["raw"]["sd_unpaired"][i] > 0
        ]
        cell["paired_over_unpaired"] = float(np.median(ratios)) if ratios else None
        out[street.value] = cell
    return out


def decide(summary):
    """Registered predictions and the draw count for the betting-model pilot's labels."""
    adjusted = summary["allin_ev"]
    final = {street.value: adjusted[street.value]["reliability"]["64"] for street in STREETS}
    checks = {
        "P1": summary["allin_ev_minus_raw"]["reliability"]["16"]["estimate"] > 0,
        "P2": min(final, key=lambda k: final[k]["estimate"]) == Street.PREFLOP.value,
        "P3": adjusted["free_check"]["reliability"]["32"]["estimate"]
        < adjusted["facing_bet"]["reliability"]["32"]["estimate"],
        "P4": adjusted["all"]["shortfall"]["16"]["estimate"] > MAX_SHORTFALL,
    }
    draws = 64
    for n in map(str, RULE_COUNTS):
        if (
            adjusted["all"]["reliability"][n]["estimate"] >= MIN_RELIABILITY
            and adjusted["all"]["shortfall"][n]["upper"] <= MAX_SHORTFALL
        ):
            draws = int(n)
            break
    return checks, draws


def run(seed, workers, quick):
    reps, half = (1, 8) if quick else (3, 64)
    pop_seed, job_seed = derive_seeds([seed, 9812], 2)
    rng = np.random.default_rng(pop_seed)
    archetypes = tuple(ARCHETYPES) * reps
    jobs = [
        Job(str(a), sample_params(a, rng), s, half)
        for a, s in zip(archetypes, derive_seeds(job_seed, len(archetypes)), strict=True)
    ]
    targets = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(evaluate, jobs):
            targets.append(result)
            print(f"Labeled opponent {len(targets)}/{len(jobs)}", flush=True)
    counts = counts_for(half)
    config = {"workers": workers, "quick": quick, "reps": reps, "half": half}
    summary = summarize(targets, counts)
    checks, draws = (None, None) if quick else decide(summary)
    return {
        "metadata": run_metadata(seed, config),
        "summary": summary,
        "predictions": checks,
        "label_draws": draws,
        "targets": targets,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=positive_int, default=4)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.seed == 2026 and args.quick:
        parser.error("the registered seed requires the full configuration")
    if args.seed != 2026 and args.out is None:
        parser.error("provide --out for development results")
    path = args.out or RESULTS_ROOT / "phase3" / "holdem_label_stability" / "report.json"
    if args.seed == 2026 and path.exists():
        parser.error("the registered result already exists")
    print(f"Saved {save_json(run(args.seed, args.workers, args.quick), path)}", flush=True)


if __name__ == "__main__":
    main()
