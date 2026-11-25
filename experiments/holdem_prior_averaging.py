"""Isolate action-value averaging from fitting an opponent's hand history.

Step 53's post hoc zero-history comparison motivated this independent test.
The primary comparison uses the same 24 equally weighted policy vectors
sampled deterministically from the same 165-vector archetype bank. The mixture
scores every action under each policy and then averages the values. The mean
response scores the same actions under the mean of those 24 parameters. Both
use the same concrete action menu and pot-odds reference with zero earlier
hands. Pot odds and the previous 65-vector prior-mean response
provide contextual arms.

Fresh targets include stationary archetypes, noncalling controls (two pot-odds
variants and random play), always-call controls, and adaptive opponents.
Evaluate 64 duplicate deals at 100 bb and adjust all-in returns. The primary
comparison is mixture minus matched mean on noncalling controls. Pair across
opponents and report family-specific estimates.

Predictions for seed 2026, registered after development on 98 and 99:
P1. The mixture beats the matched mean on mean noncalling control returns.
P2. The mixture beats the matched mean on mean always-call returns.
P3. The mixture trails the legacy prior-mean LBR on noncalling controls.

The primary contrast is supported only if its lower paired 95% bound is
positive. At the registered size the study covers 28 opponents.

Run with ``python -m experiments.holdem_prior_averaging --seed 2026 --workers 4``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.common import RESULTS_ROOT, derive_seeds, positive_int, run_metadata, save_json
from experiments.holdem_fit_followup import policy_bank
from experiments.holdem_opponent_fit import Target
from experiments.holdem_response_evaluation import (
    ADAPTIVE_PAIRS,
    LBR_CONFIG,
    Job,
    measure,
    parametric_response,
)
from poker_lab.bots import ARCHETYPES, sample_params
from poker_lab.bots.params import BotParams
from poker_lab.evaluation.intervals import t_interval
from poker_lab.exploit.lbr.opponent_fit import OpponentFit
from poker_lab.exploit.lbr.posterior_response import PosteriorResponse, systematic_members
from poker_lab.strategy import PotOddsStrategy, StrategyAgent

ARMS = ("pot_odds", "legacy_prior", "matched_mean", "mixture")
NONCALLING = ("pot_odds_loose", "pot_odds_tight", "uniform")


@dataclass(frozen=True)
class Trial:
    job: Job
    weights: np.ndarray
    mean: BotParams
    legacy: BotParams


def actor(atoms, weights, draws, seed):
    return PosteriorResponse(
        atoms, weights, PotOddsStrategy(seed=seed), LBR_CONFIG, draws=draws, guard=False
    )


def evaluate(trial: Trial):
    job = trial.job
    seed = derive_seeds(job.target.seed, 1)[0]
    arms = {
        "pot_odds": lambda: StrategyAgent(PotOddsStrategy(seed=seed)),
        "legacy_prior": partial(parametric_response, trial.legacy),
        "matched_mean": partial(actor, (trial.mean,), np.ones(1), len(trial.weights), seed),
        "mixture": partial(actor, job.atoms, trial.weights, len(trial.weights), seed),
    }
    with threadpool_limits(limits=1):
        return {
            "name": job.target.name,
            "scores": {arm: measure(job, factory, seed) for arm, factory in arms.items()},
        }


def summarize(rows):
    scores = {arm: np.asarray([r["scores"][arm]["winrate"] for r in rows]) for arm in ARMS}
    difference = scores["mixture"] - scores["matched_mean"]
    return {
        "n": len(rows),
        "by_arm_vs_pot_odds": {
            k: t_interval(v - scores["pot_odds"]).as_dict() for k, v in scores.items()
        },
        "mixture_vs_matched_mean": t_interval(difference).as_dict(),
        "mixture_vs_legacy": t_interval(scores["mixture"] - scores["legacy_prior"]).as_dict(),
        "mixture_loses_to_mean": int(np.count_nonzero(difference < 0)),
    }


def run(seed, workers, quick):
    bank_seed, pop_seed, target_seed = derive_seeds([seed, 5006], 3)
    reps, control_reps, deals, draws = (1, 1, 24, 12) if quick else (2, 4, 64, 24)
    atoms, sparse_count = policy_bank(bank_seed, 12, 20)
    legacy = OpponentFit(atoms[:sparse_count]).mean(np.full(sparse_count, 1 / sparse_count))
    indices, weights = systematic_members(np.full(len(atoms), 1 / len(atoms)), draws)
    selected = tuple(atoms[i] for i in indices)
    mean = OpponentFit(selected).mean(weights)
    meta = run_metadata(
        seed,
        {
            "workers": workers,
            "quick": quick,
            "deals": deals,
            "draws": draws,
            "bank_size": len(atoms),
            "base_reps": reps,
            "noncalling_reps": control_reps,
            "indices": indices,
        },
    )
    rng = np.random.default_rng(pop_seed)
    cohorts = {}
    groups = (
        ("archetypes", [(a, None) for a in ARCHETYPES], reps),
        ("controls", [(p, None) for p in NONCALLING], control_reps),
        ("always_call", [("calling", None)], reps),
        ("adaptive", ADAPTIVE_PAIRS, reps),
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group, (name, pairs, repeats) in enumerate(groups):
            population = [pair for pair in pairs for _ in range(repeats)]
            seeds = derive_seeds([target_seed, group], len(population))
            jobs = []
            for i, ((policy, other), sub_seed) in enumerate(zip(population, seeds, strict=True)):
                params = sample_params(policy, rng) if name in ("archetypes", "adaptive") else None
                target = Target(i, str(policy), params, sub_seed)
                alternative = (
                    Target(i, str(other), sample_params(other, rng), sub_seed) if other else None
                )
                job = Job(target, alternative, selected, 0, (0,), draws, deals, 0)
                jobs.append(Trial(job, weights, mean, legacy))
            rows = []
            for row in pool.map(evaluate, jobs):
                rows.append(row)
                print(f"Evaluated {name} opponent {len(rows)}/{len(jobs)}", flush=True)
            families = sorted({row["name"] for row in rows})
            cohorts[name] = {
                **summarize(rows),
                "targets": rows,
                "families": {k: summarize([r for r in rows if r["name"] == k]) for k in families},
            }
    primary = cohorts["controls"]["mixture_vs_matched_mean"]
    predictions = {
        "P1": primary["estimate"] > 0,
        "P2": cohorts["always_call"]["mixture_vs_matched_mean"]["estimate"] > 0,
        "P3": cohorts["controls"]["mixture_vs_legacy"]["estimate"] < 0,
    }
    return {
        "metadata": meta,
        "cohorts": cohorts,
        "predictions": predictions,
        "primary_supported": primary["lower"] > 0,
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
    path = args.out or RESULTS_ROOT / "phase3" / "holdem_prior_averaging" / "report.json"
    if args.seed == 2026 and path.exists():
        parser.error("the registered result already exists")
    print(f"Saved {save_json(run(args.seed, args.workers, args.quick), path)}", flush=True)


if __name__ == "__main__":
    main()
