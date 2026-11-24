"""E3 offline pilot for fitted responses and a completed-hand drift fallback.

Fit 165 candidate policies from the first 100 hands, with Step 51's temperature
and prior blend. Use the next 32 completed hands to center and scale the action
residuals for each opponent. Forecast the three action kinds with the fit's 24
midpoint quantiles. Average observed minus expected action indicators within a
hand. Follow both signs of the standardized residuals with a CUSUM, subtracting
0.25 per update and flooring at zero. A crossing is latched and changes hero
play to pot odds starting with the next hand.

Run matched duplicate deals against new archetypes and three control policies.
For each target, compare stationary play and a controlled switch at deal 16 of
48, starting with the same policy and fresh instances. Each seat sees the same
switch index. Compare pot odds, prior-mean LBR, posterior averaging, the fixed
5% value guard and the drift fallback. Adjust all-in returns and compute paired
intervals across independent opponents, using only the deals after the switch
as the primary return window. Monitor false early alerts and detection delay.

The cutoff is 16, the smallest tested cutoff with at most 25% stationary
alarms on each of the two shorter development seeds, 98 and 99. The development
matches used 24 deals and tested the active fallback at cutoff 8. The registered
run tests the selected cutoff in longer matches.

Registered predictions for seed 2026:
P1. Averaging has a positive stationary mean gain over prior-mean LBR on controls.
P2. The passive monitor triggers more often after switches than on stationary paths.
P3. Drift fallback reduces mean post-switch returns versus averaging across target types.

The drift policy advances only if stationary alarms are at most 25%, at least
half of switched streams first alarm after the switch, and the lower 95% paired
bound of its post-switch gain over averaging is above zero.

Run with ``python -m experiments.holdem_response_drift --seed 2026 --workers 2``.
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.common import RESULTS_ROOT, derive_seeds, positive_int, run_metadata, save_json
from experiments.holdem_fit_followup import VARIANTS, policy_bank, posterior_variants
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
from poker_lab.bots.params import BotParams
from poker_lab.engine.agent import Agent
from poker_lab.engine.duplicate import duplicate_match
from poker_lab.evaluation.intervals import t_interval
from poker_lab.exploit.lbr.agent import LBRConfig, LocalBestResponse
from poker_lab.exploit.lbr.drift import ActionDrift, ResidualCalibration, hand_residual
from poker_lab.exploit.lbr.match import lbr_result
from poker_lab.exploit.lbr.models import ParametricBotModel
from poker_lab.exploit.lbr.opponent_fit import OpponentFit
from poker_lab.exploit.lbr.posterior_response import PosteriorResponse, systematic_members
from poker_lab.schema import HandHistory, SeatView
from poker_lab.strategy import PotOddsStrategy, StrategyAgent

ARMS = ("pot_odds", "prior", "average", "quantile", "drift")
ALARM_THRESHOLDS = (4, 6, 8, 10, 12, 16, 20)
THRESHOLD = 16
HISTORY = 100


class SwitchPolicy(Agent):
    def __init__(self, before: Agent, after: Callable[[], Agent], switch_after: int):
        self.policy = before
        self.after = after
        self.switch_after = switch_after
        self.finished = 0

    def act(self, view: SeatView, rng: random.Random):
        return self.policy.act(view, rng)

    def hand_completed(self, hand: HandHistory) -> None:
        self.policy.hand_completed(hand)
        self.finished += 1
        if self.finished == self.switch_after:
            self.policy = self.after()


class MonitoredResponse(Agent):
    def __init__(self, response, fit, weights, calibration, *, active: bool):
        self.response = response
        self.fit = fit
        self.weights = weights
        self.detector = ActionDrift(calibration, THRESHOLD)
        self.active = active
        self.decisions = 0
        self.fallbacks = 0

    def act(self, view: SeatView, rng: random.Random):
        self.decisions += 1
        if self.active and self.detector.first_alarm is not None:
            self.fallbacks += 1
            return self.response.baseline.action_distribution(view).sample(rng)
        return self.response.act(view, rng)

    def hand_completed(self, hand: HandHistory) -> None:
        if not self.active or self.detector.first_alarm is None:
            self.detector.observe(hand_residual(self.fit, self.weights, hand, hand.seat_of(HERO)))


@dataclass(frozen=True)
class Job:
    target: Target
    alternative: Target
    atoms: tuple[BotParams, ...]
    sparse: int
    draws: int
    calibration: int
    deals: int
    switch_after: int


def play(job, weights, prior, fit, monitor_weights, calibration, seed, *, switched):
    config = LBRConfig(actions=LBR_ACTIONS, flop_sample=FLOP_SAMPLE)

    def make_hero(arm):
        baseline = PotOddsStrategy(seed=seed)
        if arm == "pot_odds":
            return StrategyAgent(baseline)
        if arm == "prior":
            return LocalBestResponse(
                ParametricBotModel(prior, equity_samples=EQUITY_SAMPLES), config, seed=seed
            )
        response = PosteriorResponse(
            job.atoms, weights, baseline, config, draws=job.draws, guard=arm == "quantile"
        )
        if arm == "quantile":
            return response
        return MonitoredResponse(response, fit, monitor_weights, calibration, active=arm == "drift")

    def opponent():
        original = job.target.opponent()
        return (
            SwitchPolicy(original, job.alternative.opponent, job.switch_after)
            if switched
            else original
        )

    results, alarms = {}, {}
    for arm in ARMS:
        heroes = []

        def hero(arm=arm, heroes=heroes):
            player = make_hero(arm)
            heroes.append(player)
            return player

        match = duplicate_match(
            TABLE,
            [(HERO, hero), (OPPONENT, opponent)],
            job.deals,
            seed,
            starting_stack=STACK_BB * TABLE.big_blind,
        )
        values = np.array(
            [
                [lbr_result(hand, seat, seed)[1] for hand in hands]
                for seat, hands in enumerate(match.tables)
            ]
        ).mean(axis=0) * (100 / TABLE.big_blind)
        results[arm] = {
            "all": float(values.mean()),
            "late": float(values[job.switch_after :].mean()),
        }
        if arm in ("average", "drift"):
            alarms[arm] = [
                {
                    "alarm": h.detector.first_alarm,
                    "scores": h.detector.scores,
                    "decisions": h.decisions,
                    "fallbacks": h.fallbacks,
                }
                for h in heroes
            ]
    return {"returns": results, "monitors": alarms}


def evaluate(job: Job):
    with threadpool_limits(limits=1):
        hero_seed, hand_seed, probe_seed = derive_seeds(job.target.seed, 3)
        hands = job.target.hands(
            HISTORY + job.calibration, hero_seed=hero_seed, hand_seed=hand_seed
        )
        full_fit = OpponentFit(job.atoms)
        likelihood = next(full_fit.history_log_likelihoods(hands, 0, (HISTORY,)))
        weights = posterior_variants(likelihood, job.sparse)[VARIANTS.index("dense_regularized")]
        prior = full_fit.mean(
            np.r_[np.full(job.sparse, 1 / job.sparse), np.zeros(len(job.atoms) - job.sparse)]
        )
        indices, monitor_weights = systematic_members(weights, job.draws)
        fit = OpponentFit([job.atoms[i] for i in indices])
        calibration = ResidualCalibration.fit(
            hand_residual(fit, monitor_weights, h, 0) for h in hands[HISTORY:]
        )
        return {
            "name": job.target.name,
            "after": job.alternative.name,
            **{
                k: play(
                    job,
                    weights,
                    prior,
                    fit,
                    monitor_weights,
                    calibration,
                    probe_seed,
                    switched=k == "switch",
                )
                for k in ("stable", "switch")
            },
        }


def family_results(rows, case):
    returns = {arm: np.asarray([r[case]["returns"][arm]["late"] for r in rows]) for arm in ARMS}
    gains = {f"{a}_vs_pot_odds": returns[a] - returns["pot_odds"] for a in ARMS[1:]}
    gains["average_vs_prior"] = returns["average"] - returns["prior"]
    gains["drift_vs_average"] = returns["drift"] - returns["average"]
    return {
        "targets": len(rows),
        "gains": {k: t_interval(g).as_dict() for k, g in gains.items()},
        "below_pot_odds": {a: int(np.sum(returns[a] < returns["pot_odds"])) for a in ARMS[1:]},
    }


def summarize(rows, switch_after):
    analysis = {}
    for case in ("stable", "switch"):
        families = sorted({r["name"] for r in rows})
        analysis[case] = {
            **family_results(rows, case),
            "families": {
                f: family_results([r for r in rows if r["name"] == f], case) for f in families
            },
        }

    def crossings(case, threshold):
        first = []
        for row in rows:
            for monitor in row[case]["monitors"]["average"]:
                first.append(
                    next((i for i, x in enumerate(monitor["scores"], 1) if x >= threshold), None)
                )
        return first

    metrics = {}
    for threshold in ALARM_THRESHOLDS:
        stable = crossings("stable", threshold)
        switch = crossings("switch", threshold)
        delays = [x - switch_after for x in switch if x is not None and x > switch_after]
        metrics[threshold] = {
            "streams": len(stable),
            "stable_alarm_rate": np.mean([x is not None for x in stable]),
            "early_switch_alarm_rate": np.mean(
                [x is not None and x <= switch_after for x in switch]
            ),
            "post_switch_alarm_rate": len(delays) / len(switch),
            "median_delay": np.median(delays) if delays else None,
        }
    return {**analysis, "alarms": metrics, "targets": rows}


def run(seed, quick, workers):
    bank_seed, pop_seed, target_seed = derive_seeds([seed, 5004], 3)
    rng = np.random.default_rng(pop_seed)
    atoms, sparse = policy_bank(bank_seed, 4 if quick else 12, 6 if quick else 20)
    reps, draws, calibration, deals, switch_after = (
        (1, 12, 20, 24, 8) if quick else (2, 24, 32, 48, 16)
    )
    metadata = run_metadata(
        seed,
        {
            "quick": quick,
            "workers": workers,
            "draws": draws,
            "history": HISTORY,
            "calibration": calibration,
            "deals": deals,
            "switch_after": switch_after,
            "threshold": THRESHOLD,
            "targets_per_type": reps,
            "bank_size": len(atoms),
        },
    )
    cohorts = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, families in (("archetypes", ARCHETYPES), ("off_family", CONTROLS)):
            jobs = []
            kinds = [(i, p) for i, p in enumerate(families) for _ in range(reps)]
            seeds = derive_seeds([target_seed, len(families)], len(kinds))
            for j, ((i, policy), s) in enumerate(zip(kinds, seeds, strict=True)):
                shift = (i + len(families) // 2) % len(families)
                other = families[shift]
                arch = name == "archetypes"
                target = Target(j, str(policy), sample_params(policy, rng) if arch else None, s)
                after = replace(
                    target, name=str(other), params=sample_params(other, rng) if arch else None
                )
                jobs.append(
                    Job(target, after, atoms, sparse, draws, calibration, deals, switch_after)
                )
            rows = []
            for row in pool.map(evaluate, jobs):
                rows.append(row)
                print(f"Evaluated {name} target {len(rows)}/{len(jobs)}", flush=True)
            cohorts[name] = summarize(rows, switch_after)
    diagnostics = {k: c["alarms"][THRESHOLD] for k, c in cohorts.items()}
    off = cohorts["off_family"]["stable"]["gains"]["average_vs_prior"]
    combined = [r for c in cohorts.values() for r in c["targets"]]
    overall = summarize(combined, switch_after)
    overall.pop("targets")
    alarms = overall["alarms"][THRESHOLD]
    fallback_gain = overall["switch"]["gains"]["drift_vs_average"]
    predictions = {
        "P1": off["estimate"] > 0,
        "P2": alarms["post_switch_alarm_rate"] > alarms["stable_alarm_rate"],
        "P3": fallback_gain["estimate"] < 0,
    }
    return {
        "metadata": metadata,
        "cohorts": cohorts,
        "overall": overall,
        "diagnostics": diagnostics,
        "predictions": predictions,
        "advance_drift": alarms["stable_alarm_rate"] <= 0.25
        and alarms["post_switch_alarm_rate"] >= 0.5
        and fallback_gain["lower"] > 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=positive_int, default=2)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.seed == 2026 and args.quick:
        parser.error("the registered seed requires the full configuration")
    if args.seed != 2026 and args.out is None:
        parser.error("provide --out for development results")
    path = args.out or RESULTS_ROOT / "phase3" / "holdem_response_drift" / "report.json"
    if args.seed == 2026 and path.exists():
        parser.error("the registered result already exists")
    print(f"Saved {save_json(run(args.seed, args.quick, args.workers), path)}", flush=True)


if __name__ == "__main__":
    main()
