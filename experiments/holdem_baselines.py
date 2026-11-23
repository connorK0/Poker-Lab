"""E1. Choosing a heads-up advisor baseline at the play table's 1/2 blinds and 100 bb.

Develop on seeds 98 and 99. All hands are synthetic. Each independent block draws one
Phase 1 opponent per archetype, with equal weights across the five archetypes. All four
candidates face the same opponents and shuffled decks in both seats. Score the hero by
duplicate all-in EV (Step 45 scoring) and separately measure the four-action local best
responder's win against that exact candidate policy. A smaller LBR win is preferable.

TAG and nit play the mean-parameter action distributions. The mix averages them 50/50 at
each decision, including distinct raise amounts. For interactive cost, these distributions
and the responder use 24 board-seeded flop runouts, all turns and rivers. Pot odds uses
the play strategy's usual 200 equity samples. It has an approximate range model, but the
responder is scored against the actual policy. Report both axes in bb/100.

Pair within each block before computing uncertainty. For a switch, require the candidate's
paired population gain over pot odds to be positive and its paired LBR change negative at
simultaneous one-sided 95% confidence (Bonferroni over six bounds). Among eligible policies
take the largest mean population win, breaking ties in TAG, nit, mix order. If none pass,
keep pot odds. Pointwise two-sided 95% t intervals describe the individual measurements.

Pre-registered run: seed 2026, 256 independent blocks, eight deals per matchup per
block (2,048 duplicate deals per candidate against LBR and against each archetype).
Pilots of 16 blocks on seeds 98/99 gave LBR wins of 582/794 against pot odds, while
the other three ranged from 61 to 191 bb/100. The nit's population gain over pot odds
was 48/37 bb/100. Neither pilot selected a replacement. With 16 times as many blocks,
the nominal standard error should be about a quarter as large at comparable variance.
Predictions, set after these pilots, concern the following seed-2026 point estimates
and the selection rule above:

P1. LBR wins more than 400 bb/100 against pot odds.
P2. LBR wins less than 250 bb/100 against each of TAG, nit and the mixture.
P3. The nit gains more than 10 bb/100 over pot odds against the population.
P4. At least one candidate passes both simultaneous selection bounds.

Reproduce with ``python -m experiments.holdem_baselines --seed 2026``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.stats import t

from experiments.common import RESULTS_ROOT, derive_seeds, positive_int, run_metadata, save_json
from poker_lab.bots import ARCHETYPES, ParametricBot, sample_params
from poker_lab.bots.archetypes import Archetype, mean_params
from poker_lab.engine.duplicate import duplicate_match
from poker_lab.exploit.lbr.agent import LBRConfig, LocalBestResponse
from poker_lab.exploit.lbr.match import lbr_match, lbr_result
from poker_lab.exploit.lbr.models import (
    EqualMixtureModel,
    ParametricBotModel,
    PotOddsModel,
    RangeModelStrategy,
)
from poker_lab.schema import TableConfig
from poker_lab.strategy import PotOddsStrategy, StrategyAgent

CANDIDATES = ("pot_odds", "tag", "nit", "mix")
FLOP_SAMPLE = 24
TABLE = TableConfig("e1", 2, 1, 2)
STACK = 100 * TABLE.big_blind


def candidate(name, seed):
    if name == "pot_odds":
        return lambda: StrategyAgent(PotOddsStrategy(seed=seed)), PotOddsModel()
    tag = ParametricBotModel(mean_params(Archetype.TAG), name="tag")
    nit = ParametricBotModel(mean_params(Archetype.NIT), name="nit")
    model = {"tag": tag, "nit": nit, "mix": EqualMixtureModel(tag, nit)}[name]
    return lambda: StrategyAgent(RangeModelStrategy(model, flop_sample=FLOP_SAMPLE)), model


def block(block_seed: int, deals: int) -> dict:
    pop_seed, match_seed, lbr_seed, policy_seed = derive_seeds(block_seed, 4)
    rng = np.random.default_rng(pop_seed)
    population = {a.value: sample_params(a, rng) for a in ARCHETYPES}
    out = {}
    for name in CANDIDATES:
        make, model = candidate(name, policy_seed)
        response = lbr_match(
            make,
            partial(LocalBestResponse, model, LBRConfig(flop_sample=FLOP_SAMPLE)),
            n_deals=deals,
            seed=lbr_seed,
            big_blind=TABLE.big_blind,
        )
        by_bot = {}
        for archetype, params in population.items():
            match = duplicate_match(
                TABLE,
                [("hero", make), ("bot", partial(ParametricBot, params))],
                deals,
                match_seed,
                starting_stack=STACK,
            )
            ev = [
                lbr_result(hand, seat, match_seed)[1]
                for seat, hands in enumerate(match.tables)
                for hand in hands
            ]
            by_bot[archetype] = float(np.mean(ev) * 100 / TABLE.big_blind)
        out[name] = {
            "lbr": float(response.per_deal.mean() * 100 / TABLE.big_blind),
            "population": float(np.mean(list(by_bot.values()))),
            "by_archetype": by_bot,
        }
    return out


def interval(values, critical):
    mean = float(np.mean(values))
    half = float(critical * np.std(values, ddof=1) / np.sqrt(len(values)))
    return {"mean": mean, "lo": mean - half, "hi": mean + half}


def summarize(blocks):
    df = len(blocks) - 1
    critical, family = t.ppf(0.975, df), t.ppf(1 - 0.05 / 6, df)
    rows, eligible = {}, []
    for name in CANDIDATES:
        row = {}
        for metric in ("population", "lbr"):
            values = np.array([b[name][metric] for b in blocks])
            diff = values - [b["pot_odds"][metric] for b in blocks]
            row[metric] = interval(values, critical)
            row[f"{metric}_difference"] = interval(diff, critical)
            bound = "lo" if metric == "population" else "hi"
            row[f"{metric}_selection_bound"] = interval(diff, family)[bound]
        row["by_archetype"] = {
            a.value: interval([b[name]["by_archetype"][a.value] for b in blocks], critical)
            for a in ARCHETYPES
        }
        rows[name] = row
        if row["population_selection_bound"] > 0 and row["lbr_selection_bound"] < 0:
            eligible.append(name)
    selected = max(eligible, key=lambda k: rows[k]["population"]["mean"], default="pot_odds")
    return {
        "rows": rows,
        "selected": selected,
        "eligible": eligible,
        "predictions": {
            "P1": rows["pot_odds"]["lbr"]["mean"] > 400,
            "P2": all(rows[k]["lbr"]["mean"] < 250 for k in CANDIDATES[1:]),
            "P3": rows["nit"]["population_difference"]["mean"] > 10,
            "P4": bool(eligible),
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--blocks", type=positive_int, default=256)
    ap.add_argument("--deals", type=positive_int, default=8, help="duplicate deals per block")
    ap.add_argument("--workers", type=positive_int, default=2)
    ap.add_argument("--out", type=Path, default=RESULTS_ROOT / "phase2" / "holdem_baselines")
    args = ap.parse_args()
    if args.blocks < 2:
        ap.error("intervals need at least two independent blocks")
    config = {
        "blocks": args.blocks,
        "deals": args.deals,
        "flop_sample": FLOP_SAMPLE,
        "stack_bb": 100,
        "big_blind": TABLE.big_blind,
        "candidates": CANDIDATES,
    }
    meta = run_metadata(args.seed, config)
    seeds = derive_seeds(args.seed, args.blocks)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        blocks = list(pool.map(partial(block, deals=args.deals), seeds))
    result = {"meta": meta, **summarize(blocks), "blocks": blocks}
    save_json(result, args.out / "baselines.json")
    for name, row in result["rows"].items():
        print(name, *(f"{m} {row[m]['mean']:.1f}" for m in ("population", "lbr")))
    print("Selected:", result["selected"])


if __name__ == "__main__":
    main()
