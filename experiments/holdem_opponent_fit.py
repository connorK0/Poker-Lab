"""E2: fit a heads-up opponent from redacted synthetic hands and score future decisions.

The fit sums over legal hole cards for each completed hand and updates a uniform prior
over 65 fixed parameter vectors (each of the five archetype centers and 12 draws per
archetype). The held-out forecast filters cards and policy atoms as actions arrive.
This finite prior is a pilot for continuous inference. Effective support measures
concentration across its atoms. Histories are nested and every budget predicts the same
later deals. Compare action-kind log loss with zero-history Bayes, a profile-assisted
tree, and a compact MLP trained and calibrated on independent synthetic leagues.

Fifteen independently sampled archetype opponents play 400 hands each against the E1
pot-odds baseline. Nine controls use calling, pot odds or uniform random play. Use the
first 0/30/100/300 hands to fit and the last 100 to score. Aggregate decision loss within
each player and report intervals across players. A separate 48-deal duplicate LBR probe
uses the prior mean, the 300-hand posterior mean and the true parameters against each
in-family bot, with common deals and all-in adjustment. Intervals are paired by bot.
This probe compares parameter choices within LBR and does not test the E3 safety gate.

The smaller development runs on seeds 98 and 99 motivate the direction of P1 and P2.
They disagree on comparative adaptation and give mixed evidence on response quality.
Registered predictions (seed 2026):
P1. At 300 hands, mean in-family log loss is lower than at zero hands and than the tree.
P2. Prior-scaled parameter MAE drops by at least 35% at 300 hands.
P3. At 300 hands, the in-family log-loss improvement over the prior exceeds the
    improvement on controls.
P4. The 300-hand LBR mean improves over the prior-mean LBR and lies below true-parameter LBR.
P5. At 300 hands, median effective support is five atoms or fewer in both cohorts.

Run with ``python -m experiments.holdem_opponent_fit --seed 2026 --workers 3``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.common import RESULTS_ROOT, derive_seeds, positive_int, run_metadata, save_json
from experiments.holdem_action_learning import (
    ControlSpec,
    Pool,
    action_examples,
    examples,
    fit_and_predict,
    generate,
    summarize,
    t_interval,
)
from experiments.holdem_baselines import TABLE
from poker_lab.bots import ARCHETYPES, ParametricBot, sample_params
from poker_lab.bots.archetypes import mean_params
from poker_lab.bots.params import PARAM_NAMES, BotParams
from poker_lab.engine.simulator import SeatedPlayer, TableSimulator
from poker_lab.exploit.lbr.agent import LBRConfig, LocalBestResponse
from poker_lab.exploit.lbr.match import lbr_match
from poker_lab.exploit.lbr.models import ParametricBotModel
from poker_lab.exploit.lbr.opponent_fit import (
    EQUITY_SAMPLES,
    FLOP_SAMPLE,
    LAPSE_RATE,
    SIZE_SIGMA,
    OpponentFit,
)
from poker_lab.profiling.stats import hand_counters
from poker_lab.schema import redact_hole_cards
from poker_lab.strategy import PotOddsStrategy, StrategyAgent

HERO, OPPONENT = "hero", "opponent"
CONTROLS = ("calling", "pot_odds_loose", "uniform")
TRAINING = (("train", 8, 2, 2), ("calibration", 2, 2, 2))
STACK_BB = 100
HISTORIES = (0, 30, 100, 300)
LBR_ACTIONS = ("fold", "call", "half", "pot", "allin")


@dataclass(frozen=True)
class Target:
    index: int
    name: str
    params: BotParams | None
    seed: int

    def opponent(self):
        if self.params is not None:
            return ParametricBot(self.params, equity_samples=EQUITY_SAMPLES)
        return ControlSpec(OPPONENT, self.name, self.seed).make_agent(equity_samples=EQUITY_SAMPLES)

    def hands(self, count: int, *, hero_seed: int, hand_seed: int):
        simulator = TableSimulator(
            TABLE,
            [
                SeatedPlayer(0, HERO, StrategyAgent(PotOddsStrategy(seed=hero_seed))),
                SeatedPlayer(1, OPPONENT, self.opponent()),
            ],
            seed=hand_seed,
            starting_stack=STACK_BB * TABLE.big_blind,
            validate=False,
        )
        return [redact_hole_cards(h, viewer_seat=0) for h in simulator.play(count)]


@dataclass(frozen=True)
class Job:
    target: Target
    atoms: tuple[BotParams, ...]
    histories: tuple[int, ...]
    holdout: int
    probe_deals: int


def response_probe(target: Target, models: dict[str, BotParams], deals: int, seed: int):
    results = {}
    for name, params in models.items():
        result = lbr_match(
            target.opponent,
            lambda params=params: LocalBestResponse(
                ParametricBotModel(params, equity_samples=EQUITY_SAMPLES),
                LBRConfig(actions=LBR_ACTIONS, flop_sample=FLOP_SAMPLE),
                seed=seed,
            ),
            n_deals=deals,
            seed=seed,
            stack_bb=STACK_BB,
            big_blind=TABLE.big_blind,
        )
        results[name] = float(np.mean(result.per_deal) * 100 / TABLE.big_blind)
    return results


def evaluate_target(job: Job):
    target, histories = job.target, job.histories
    with threadpool_limits(limits=1):
        hero_seed, hand_seed, probe_seed = derive_seeds(target.seed, 3)
        hands = target.hands(histories[-1] + job.holdout, hero_seed=hero_seed, hand_seed=hand_seed)
        counters = np.asarray([dict(hand_counters(h))[OPPONENT] for h in hands])
        fit = OpponentFit(job.atoms)
        posteriors = fit.posteriors(hands, 0, histories)
        rows, probabilities = [], []
        for seq in range(histories[-1], len(hands)):
            hand = hands[seq]
            forecasts = list(fit.predict(hand, 0, posteriors))
            observed = [
                (target.index, seq, *context, *prefix.ravel(), label)
                for pid, context, prefix, label in action_examples(hand)
                if pid == OPPONENT
            ]
            for row, (label, probs) in zip(observed, forecasts, strict=True):
                if row[-1] != label or not np.allclose(probs.sum(axis=1), 1):
                    raise ValueError("held-out decision predictions are misaligned or unnormalized")
                rows.append(row)
                probabilities.append(probs)
        means = [fit.mean(w) for w in posteriors]
        support = 1 / np.square(posteriors).sum(axis=1)
        details = {
            "name": target.name,
            "support": support,
            "maximum_weight": posteriors.max(axis=1),
        }
        if target.params is not None:
            error = np.abs(np.stack([m.to_array() for m in means]) - target.params.to_array())
            details["error"] = error / fit.params.std(axis=0)
            details["probe"] = response_probe(
                target,
                {"prior": means[0], "fitted": means[-1], "oracle": target.params},
                job.probe_deals,
                probe_seed,
            )
        return np.asarray(rows), counters, np.asarray(probabilities), details


def predict_baselines(pools, evaluate, histories, seed, quick):
    import torch

    torch.set_num_threads(3)
    output = {}
    with threadpool_limits(limits=3):
        train = examples(pools["train"], histories, seed)
        calibration = examples(pools["calibration"], histories, seed)
        for model in ("tree", "compact"):
            print(f"Fitting {model} comparator", flush=True)
            output[model], _, _ = fit_and_predict(
                train,
                calibration,
                evaluate,
                model,
                seed,
                4 if quick else 12,
            )
    return output


def score(pools, histories, results, seed, quick):
    evaluate, posterior_probs = {}, {}
    details = {}
    for cohort, targets in results.items():
        rows, counts, probabilities, stats = zip(*targets, strict=True)
        ids = [f"{i + 1} {s['name']}" for i, s in enumerate(stats)]
        pool = Pool(
            np.concatenate(rows), list(counts), ids, np.arange(len(ids)), sum(map(len, counts))
        )
        combined = np.concatenate(probabilities)
        for i, size in enumerate(histories):
            evaluate[cohort, size] = examples(pool, histories, seed, size, limit=None)
            posterior_probs[cohort, size] = combined[:, i]
        details[cohort] = {
            "players": dict(zip(ids, stats, strict=True)),
            "support_median": np.median([s["support"] for s in stats], axis=0),
        }
    baselines = predict_baselines(pools, evaluate, histories, seed, quick)
    scores = {cohort: {} for cohort in results}
    for (cohort, size), data in evaluate.items():
        players = list(details[cohort]["players"])
        probabilities = {name: models[cohort, size] for name, models in baselines.items()}
        probabilities["range"] = posterior_probs[cohort, size]
        scores[cohort][str(size)] = summarize(data, probabilities, players)
    return scores, details


def outcomes(scores, details, histories):
    first, last = map(str, (histories[0], histories[-1]))
    adaptation = {}
    for cohort, scores_at_size in scores.items():
        losses = [scores_at_size[n]["models"]["range"]["by_player"] for n in (first, last)]
        adaptation[cohort] = t_interval([losses[0][p] - losses[1][p] for p in losses[0]]).as_dict()
    in_family = list(details["archetypes"]["players"].values())
    errors = np.mean([s["error"] for s in in_family], axis=0)
    mae = errors.mean(axis=1)
    probes = {
        k: np.asarray([s["probe"][k] for s in in_family]) for k in ("prior", "fitted", "oracle")
    }
    intervals = {k: t_interval(values).as_dict() for k, values in probes.items()}
    for k, a, b in (
        ("fitted_minus_prior", "fitted", "prior"),
        ("oracle_minus_fitted", "oracle", "fitted"),
        ("oracle_minus_prior", "oracle", "prior"),
    ):
        intervals[k] = t_interval(probes[a] - probes[b]).as_dict()
    main = scores["archetypes"][last]["models"]
    gain = adaptation["archetypes"]["estimate"]
    reduction = 1 - mae[-1] / mae[0]
    predictions = {
        "P1": gain > 0 and main["range"]["gain_vs_tree"]["estimate"] > 0,
        "P2": reduction >= 0.35,
        "P3": gain > adaptation["off_family"]["estimate"],
        "P4": probes["prior"].mean() < probes["fitted"].mean() < probes["oracle"].mean(),
        "P5": all(cohort["support_median"][-1] <= 5 for cohort in details.values()),
    }
    return {
        "predictions": predictions,
        "adaptation_gain": adaptation,
        "parameter_names": PARAM_NAMES,
        "parameter_mae": mae,
        "parameter_mae_by_name": errors,
        "parameter_reduction": reduction,
        "response": intervals,
    }


def run(seed: int, workers: int, quick: bool):
    prior_seed, pop_seed, target_seed, training_seed, fit_seed = derive_seeds([seed, 5002], 5)
    histories = (0, 10, 30, 100) if quick else HISTORIES
    holdout, reps, draws, deals = (25, 1, 4, 12) if quick else (100, 3, 12, 48)
    meta = run_metadata(
        seed,
        {
            "histories": histories,
            "heldout_hands_per_player": holdout,
            "targets_per_type": reps,
            "draws_per_archetype": draws,
            "response_deals_per_player": deals,
            "workers": workers,
            "flop_sample": FLOP_SAMPLE,
            "equity_samples": EQUITY_SAMPLES,
            "lapse_rate": LAPSE_RATE,
            "size_sigma": SIZE_SIGMA,
            "stack_bb": STACK_BB,
            "blind_chips": TABLE.big_blind,
            "training_leagues": TRAINING,
            "epochs": 4 if quick else 12,
            "quick": quick,
        },
    )
    rng = np.random.default_rng(prior_seed)
    atoms = tuple(
        p
        for arch in ARCHETYPES
        for p in (mean_params(arch), *(sample_params(arch, rng) for _ in range(draws)))
    )
    rng = np.random.default_rng(pop_seed)
    jobs = {}
    for cohort, policies in (("archetypes", ARCHETYPES), ("off_family", CONTROLS)):
        members = [p for p in policies for _ in range(reps)]
        seeds = derive_seeds([target_seed, len(policies)], len(members))
        jobs[cohort] = [
            Job(
                Target(
                    i,
                    str(policy),
                    sample_params(policy, rng) if cohort == "archetypes" else None,
                    sub_seed,
                ),
                atoms,
                histories,
                holdout,
                deals,
            )
            for i, (policy, sub_seed) in enumerate(zip(members, seeds, strict=True))
        ]
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as processes:
        for cohort, batch in jobs.items():
            results[cohort] = []
            for result in processes.map(evaluate_target, batch):
                results[cohort].append(result)
                print(
                    f"Evaluated {cohort} opponent {len(results[cohort])}/{len(batch)}", flush=True
                )
    pools = generate(training_seed, workers, quick, plan=TRAINING)
    scores, details = score(pools, histories, results, fit_seed, quick)
    return {
        "metadata": meta,
        "scores": scores,
        "details": details,
        "training_hands": {k: p.hands for k, p in pools.items()},
        **outcomes(scores, details, histories),
    }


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
    path = args.out or RESULTS_ROOT / "phase3" / "holdem_opponent_fit" / "report.json"
    if args.seed == 2026 and path.exists():
        parser.error("the registered result already exists")
    report = run(args.seed, args.workers, args.quick)
    print(f"Saved {save_json(report, path)}", flush=True)


if __name__ == "__main__":
    main()
