"""E2 follow-up: bank density, posterior regularization, and an offline response guard.

E2 chose this follow-up after its 65-vector fit concentrated around one vector and
the fitted-mean local best response (LBR) fell short of the prior-mean response.
This experiment uses new independent opponents and deals. The two-by-two forecast
comparison crosses the original-size and a nested 165-vector archetype bank with
ordinary and regularized inference. The regularized update divides cumulative log
likelihood by four and blends 10% of the original uniform prior into the result.
Evaluate all fits on the same last 100 of 400 hands against each opponent, with
earlier history sizes 0, 30, 100 and 300. Forecast scores are log loss, Brier score,
and top-label calibration error. Effective support measures concentration.

At 100 hands, run a fixed-menu local response on separate duplicate deals, with
100 bb starting stacks and all-in adjustment. Compare the original-size prior mean
and fitted mean, the regularized dense fitted mean, and posterior-averaged utilities
with and without a guard. The guarded policy takes the best mean-gain action only
when its 5th-percentile gain over the pot-odds policy is positive. The posterior
response uses 24 deterministic midpoint quantiles and the existing LBR replay model.
It is evaluated separately from the forecasts. The responses use the E1 pot-odds
policy as a fixed match comparator. Results are paired and intervals are across bots.

The smaller runs on seeds 98 and 99 motivate the following registered predictions
for seed 2026:
P1. At 100 hands, dense regularization at least doubles median effective support on
    archetypes and increases it on controls.
P2. The dense fit improves mean archetype log loss over the sparse fit at 100 hands.
P3. Dense regularization reduces mean control log loss compared with the dense fit.
P4. The guarded response earns less on controls than the unguarded averaged response.

Advance the guarded policy to a larger evaluation only if the lower paired 95% bound
over pot odds exceeds zero in both cohorts. This is an offline pilot. Stability
monitoring and responsive opponents belong in the next evaluation.

Run with ``python -m experiments.holdem_fit_followup --seed 2026 --workers 3``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from experiments.common import RESULTS_ROOT, derive_seeds, positive_int, run_metadata, save_json
from experiments.holdem_opponent_fit import (
    CONTROLS,
    EQUITY_SAMPLES,
    FLOP_SAMPLE,
    HERO,
    LBR_ACTIONS,
    OPPONENT,
    STACK_BB,
    TABLE,
    Target,
)
from poker_lab.bots import ARCHETYPES, sample_params
from poker_lab.bots.archetypes import mean_params
from poker_lab.bots.params import BotParams
from poker_lab.engine.duplicate import duplicate_match
from poker_lab.evaluation.intervals import t_interval
from poker_lab.evaluation.metrics import brier, expected_calibration_error, per_row_log_loss
from poker_lab.exploit.lbr.agent import LBRConfig, LocalBestResponse
from poker_lab.exploit.lbr.match import lbr_result
from poker_lab.exploit.lbr.models import ParametricBotModel
from poker_lab.exploit.lbr.opponent_fit import OpponentFit
from poker_lab.exploit.lbr.posterior_response import PosteriorResponse
from poker_lab.strategy import PotOddsStrategy, StrategyAgent

HISTORIES = (0, 30, 100, 300)
PROBE_HISTORY = 100
TEMPERATURE = 4.0
PRIOR_BLEND = 0.10
VARIANTS = ("sparse", "dense", "sparse_regularized", "dense_regularized")
RESPONSES = ("pot_odds", "prior_mean", "sparse_mean", "regularized_mean", "average", "guarded")
FORECAST_METRICS = ("loss", "brier", "ece")


@dataclass(frozen=True)
class Job:
    target: Target
    atoms: tuple[BotParams, ...]
    sparse_count: int
    histories: tuple[int, ...]
    holdout: int
    probe_deals: int
    draws: int


def posterior_variants(evidence: np.ndarray, sparse_count: int) -> np.ndarray:
    bank_size = len(evidence)
    sparse = softmax(evidence[:sparse_count])
    dense = softmax(evidence)
    sparse_reg = (1 - PRIOR_BLEND) * softmax(evidence[:sparse_count] / TEMPERATURE)
    dense_reg = (1 - PRIOR_BLEND) * softmax(evidence / TEMPERATURE)
    sparse_reg += PRIOR_BLEND / sparse_count
    dense_reg += PRIOR_BLEND / bank_size
    padding = bank_size - sparse_count
    return np.stack(
        [np.pad(sparse, (0, padding)), dense, np.pad(sparse_reg, (0, padding)), dense_reg]
    )


def forecast_scores(hands, fit, posteriors):
    histories, variants, atoms = posteriors.shape
    matrix = posteriors.reshape(histories * variants, atoms)
    forecasts = [item for hand in hands for item in fit.predict(hand, 0, matrix)]
    labels = np.asarray([label for label, _ in forecasts])
    probs = np.stack([p for _, p in forecasts]).reshape(len(labels), histories, variants, 3)
    if not np.allclose(probs.sum(axis=-1), 1):
        raise ValueError("held-out forecast probabilities must sum to one")
    metrics = np.empty((histories, variants, len(FORECAST_METRICS)))
    for h in range(histories):
        for v in range(variants):
            p = probs[:, h, v]
            metrics[h, v] = (
                np.mean(per_row_log_loss(labels, p)),
                brier(labels, p),
                expected_calibration_error(labels, p),
            )
    return len(labels), metrics


def played_response(job: Job, fit: OpponentFit, posteriors: np.ndarray, probe_seed: int):
    at = job.histories.index(PROBE_HISTORY)
    e2_weights = posteriors[at, VARIANTS.index("sparse")]
    weights = posteriors[at, VARIANTS.index("dense_regularized")]
    prior = posteriors[0, VARIANTS.index("sparse")]
    config = LBRConfig(actions=LBR_ACTIONS, flop_sample=FLOP_SAMPLE)

    def pot_odds():
        return PotOddsStrategy(seed=probe_seed)

    def mean_response(row):
        return LocalBestResponse(
            ParametricBotModel(fit.mean(row), equity_samples=EQUITY_SAMPLES),
            config,
            seed=probe_seed,
        )

    def average_response(guard):
        return PosteriorResponse(
            job.atoms, weights, pot_odds(), config, draws=job.draws, guard=guard
        )

    factories = {
        "pot_odds": lambda: StrategyAgent(pot_odds()),
        "prior_mean": partial(mean_response, prior),
        "sparse_mean": partial(mean_response, e2_weights),
        "regularized_mean": partial(mean_response, weights),
        "average": partial(average_response, False),
        "guarded": partial(average_response, True),
    }
    returns, fallback = {}, {}
    for name, factory in factories.items():
        agents = []

        def tracked(factory=factory, agents=agents):
            agent = factory()
            agents.append(agent)
            return agent

        result = duplicate_match(
            TABLE,
            [(HERO, tracked), (OPPONENT, job.target.opponent)],
            job.probe_deals,
            probe_seed,
            starting_stack=STACK_BB * TABLE.big_blind,
        )
        gains = [
            lbr_result(h, seat, probe_seed)[1]
            for seat, hands in enumerate(result.tables)
            for h in hands
        ]
        returns[name] = float(np.mean(gains) * 100 / TABLE.big_blind)
        if name in ("average", "guarded"):
            fallback[name] = {
                k: sum(getattr(a, k) for a in agents) for k in ("fallbacks", "decisions")
            }
    return returns, fallback


def evaluate(job: Job):
    with threadpool_limits(limits=1):
        hero_seed, hand_seed, probe_seed = derive_seeds(job.target.seed, 3)
        n = job.histories[-1]
        hands = job.target.hands(n + job.holdout, hero_seed=hero_seed, hand_seed=hand_seed)
        fit = OpponentFit(job.atoms)
        posteriors = np.stack(
            [
                posterior_variants(x, job.sparse_count)
                for x in fit.history_log_likelihoods(hands, 0, job.histories)
            ]
        )
        decisions, metrics = forecast_scores(hands[n:], fit, posteriors)
        returns, fallback = played_response(job, fit, posteriors, probe_seed)
        return {
            "name": job.target.name,
            "metrics": metrics,
            "decisions": decisions,
            "support": 1 / np.square(posteriors).sum(axis=2),
            "response": returns,
            "fallback": fallback,
        }


def summarize(rows, histories):
    metrics = np.stack([r["metrics"] for r in rows])
    supports = np.stack([r["support"] for r in rows])
    forecast = {}
    for h, size in enumerate(histories):
        forecast[size] = {}
        for v, name in enumerate(VARIANTS):
            forecast[size][name] = {
                **{
                    k: t_interval(metrics[:, h, v, i]).as_dict()
                    for i, k in enumerate(FORECAST_METRICS)
                },
                "support": np.median(supports[:, h, v]),
            }
    at = histories.index(PROBE_HISTORY)
    loss = {k: metrics[:, at, v, 0] for v, k in enumerate(VARIANTS)}
    forecast_gain = {
        "dense_vs_sparse": t_interval(loss["sparse"] - loss["dense"]).as_dict(),
        "regularized_vs_dense": t_interval(loss["dense"] - loss["dense_regularized"]).as_dict(),
        "regularized_vs_sparse": t_interval(loss["sparse"] - loss["dense_regularized"]).as_dict(),
    }
    returns = {name: np.asarray([row["response"][name] for row in rows]) for name in RESPONSES}
    response = {name: t_interval(r).as_dict() for name, r in returns.items()}
    response_gain = {
        name: t_interval(r - returns["pot_odds"]).as_dict()
        for name, r in returns.items()
        if name != "pot_odds"
    }
    response_gain["guarded_vs_average"] = t_interval(
        returns["guarded"] - returns["average"]
    ).as_dict()
    response_gain["average_vs_regularized_mean"] = t_interval(
        returns["average"] - returns["regularized_mean"]
    ).as_dict()
    response_gain["guarded_vs_prior_mean"] = t_interval(
        returns["guarded"] - returns["prior_mean"]
    ).as_dict()
    below_baseline = {
        name: int(np.count_nonzero(r < returns["pot_odds"]))
        for name, r in returns.items()
        if name != "pot_odds"
    }
    fallback = {}
    for name in ("average", "guarded"):
        values = [row["fallback"][name] for row in rows]
        counts = {k: sum(v[k] for v in values) for k in ("fallbacks", "decisions")}
        fallback[name] = {**counts, "rate": counts["fallbacks"] / counts["decisions"]}
    return {
        "forecast": forecast,
        "forecast_gain": forecast_gain,
        "response": response,
        "response_gain": response_gain,
        "fallback": fallback,
        "opponents_below_baseline": below_baseline,
        "decisions": sum(row["decisions"] for row in rows),
        "targets": rows,
    }


def outcomes(cohorts):
    arch, controls = (cohorts[name] for name in ("archetypes", "off_family"))
    arch_fits, control_fits = [c["forecast"][PROBE_HISTORY] for c in (arch, controls)]
    predictions = {
        "P1": arch_fits["dense_regularized"]["support"] >= 2 * arch_fits["dense"]["support"]
        and control_fits["dense_regularized"]["support"] > control_fits["dense"]["support"],
        "P2": arch["forecast_gain"]["dense_vs_sparse"]["estimate"] > 0,
        "P3": controls["forecast_gain"]["regularized_vs_dense"]["estimate"] > 0,
        "P4": controls["response_gain"]["guarded_vs_average"]["estimate"] < 0,
    }
    advance = all(c["response_gain"]["guarded"]["lower"] > 0 for c in cohorts.values())
    return {"predictions": predictions, "advance_guarded": advance}


def policy_bank(seed: int, sparse: int, additional: int):
    rng = np.random.default_rng(seed)
    sparse_bank = tuple(
        p
        for a in ARCHETYPES
        for p in (mean_params(a), *(sample_params(a, rng) for _ in range(sparse)))
    )
    atoms = sparse_bank + tuple(
        sample_params(a, rng) for a in ARCHETYPES for _ in range(additional)
    )
    return atoms, len(sparse_bank)


def run(seed: int, workers: int, quick: bool):
    prior_seed, pop_seed, target_seed = derive_seeds([seed, 5003], 3)
    histories = (0, 30, 100) if quick else HISTORIES
    sparse, additional, reps, holdout, deals, draws = (
        (4, 6, 1, 25, 12, 12) if quick else (12, 20, 3, 100, 64, 24)
    )
    config = {
        "histories": histories,
        "sparse_draws_per_archetype": sparse,
        "additional_draws_per_archetype": additional,
        "targets_per_type": reps,
        "heldout_hands_per_player": holdout,
        "probe_deals_per_player": deals,
        "probe_history": PROBE_HISTORY,
        "response_draws": draws,
        "workers": workers,
        "temperature": TEMPERATURE,
        "prior_blend": PRIOR_BLEND,
        "quick": quick,
        "stack_bb": STACK_BB,
        "equity_samples": EQUITY_SAMPLES,
        "flop_sample": FLOP_SAMPLE,
    }
    metadata = run_metadata(seed, config)
    atoms, sparse_count = policy_bank(prior_seed, sparse, additional)
    rng = np.random.default_rng(pop_seed)
    cohorts = {}
    with ProcessPoolExecutor(max_workers=workers) as processes:
        for cohort, families in (("archetypes", ARCHETYPES), ("off_family", CONTROLS)):
            policies = [p for p in families for _ in range(reps)]
            seeds = derive_seeds([target_seed, len(families)], len(policies))
            jobs = []
            for i, (policy, sub_seed) in enumerate(zip(policies, seeds, strict=True)):
                params = sample_params(policy, rng) if cohort == "archetypes" else None
                target = Target(i, str(policy), params, sub_seed)
                jobs.append(Job(target, atoms, sparse_count, histories, holdout, deals, draws))
            rows = []
            for row in processes.map(evaluate, jobs):
                rows.append(row)
                print(f"Evaluated {cohort} opponent {len(rows)}/{len(jobs)}", flush=True)
            cohorts[cohort] = summarize(rows, histories)
    return {"metadata": metadata, "cohorts": cohorts, **outcomes(cohorts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=positive_int, default=3)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.seed == 2026 and args.quick:
        parser.error("the registered seed requires the full configuration")
    if args.seed != 2026 and args.out is None:
        parser.error("provide --out for development results")
    path = args.out or RESULTS_ROOT / "phase3" / "holdem_fit_followup" / "report.json"
    if args.seed == 2026 and path.exists():
        parser.error("the registered result already exists")
    print(f"Saved {save_json(run(args.seed, args.workers, args.quick), path)}", flush=True)


if __name__ == "__main__":
    main()
