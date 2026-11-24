"""E4: evaluate fitted heads-up responses against prior play and adaptive opponents.

For each fresh target, generate a nested history against a pot-odds hero. Freeze
the fit and statistical profile at each history budget before playing separate
duplicate matches. An adaptive target responds to the hero's public aggression
within each match. It starts in pressure mode at the beginning of every match.

Compare pot odds, prior-mean LBR, the fold-equity heuristic, and a posterior-
averaged response. Test two fifth-percentile guards, using pot odds or the prior
LBR action as the fallback. Include a true-parameter LBR reference for stationary
archetypes. At 100 hands, also probe one configured hero per cohort with fixed
LBR attackers that assume pot-odds or prior-mean opponent play.

Registered predictions for seed 2026, informed by development seeds 98 and 99:
P1. At 100 hands, the prior LBR beats pot odds and averaging trails prior LBR
    on mean stationary archetype returns.
P2. At 100 hands, averaging beats prior LBR and its own zero-history version
    on mean stationary control returns.
P3. At 100 hands, the pot-odds guard earns more than the prior-anchored guard
    on the adaptive cohort.
P4. Averaging at 3,000 hands still trails prior LBR on mean archetype returns.

The primary candidate is the pot-odds guard at 100 hands. It advances only
if the lower paired 95% bounds over both prior LBR and its own zero-history
version are positive in each of the three cohorts. The other contrasts are
diagnostic. The primary candidate is frozen before the full run.

Run with ``python -m experiments.holdem_response_evaluation --seed 2026 --workers 4``.
"""

from __future__ import annotations

import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter_ns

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
from poker_lab.advisor.advisor import Advisor
from poker_lab.bots import ARCHETYPES, Archetype, sample_params
from poker_lab.bots.adaptive_holdem import AdaptiveHoldemBot
from poker_lab.bots.params import BotParams
from poker_lab.engine.agent import Agent
from poker_lab.engine.duplicate import duplicate_match
from poker_lab.engine.simulator import SeatedPlayer, TableSimulator
from poker_lab.evaluation.intervals import t_interval
from poker_lab.exploit.engines import FoldEquityHeuristic
from poker_lab.exploit.lbr.agent import LBRConfig, LocalBestResponse
from poker_lab.exploit.lbr.match import lbr_match, lbr_result
from poker_lab.exploit.lbr.models import ParametricBotModel, PotOddsModel
from poker_lab.exploit.lbr.opponent_fit import OpponentFit
from poker_lab.exploit.lbr.posterior_response import PosteriorResponse
from poker_lab.profiling.profile_store import ProfileStore
from poker_lab.schema import HandHistory, SeatView, redact_hole_cards
from poker_lab.strategy import PotOddsStrategy, StrategyAgent
from poker_lab.strategy.base import ActionDistribution, StrategyProvider

HISTORIES = (0, 30, 100, 300, 1000, 3000)
LBR_CONFIG = LBRConfig(actions=LBR_ACTIONS, flop_sample=FLOP_SAMPLE)
PRIMARY = 100
PRIMARY_ARM = "pot_guard"
FITTED_ARMS = ("average", "pot_guard", "prior_guard")
ADAPTIVE_PAIRS = ((Archetype.MANIAC, Archetype.CALLING_STATION), (Archetype.LAG, Archetype.TAG))


@dataclass(frozen=True)
class Job:
    target: Target
    alternative: Target | None
    atoms: tuple[BotParams, ...]
    sparse: int
    histories: tuple[int, ...]
    draws: int
    deals: int
    attack_deals: int

    def opponent(self) -> Agent:
        default = self.target.opponent()
        if self.alternative is None:
            return default
        return AdaptiveHoldemBot(default, self.alternative.opponent(), HERO)


class PriorStrategy(StrategyProvider):
    """Expose the same concrete decision as the unfitted prior LBR arm."""

    def __init__(self, params: BotParams) -> None:
        self.agent = parametric_response(params)
        self.rng = random.Random(0)

    def action_distribution(self, view: SeatView) -> ActionDistribution:
        return ActionDistribution.pure(self.agent.act(view, self.rng))


class FixedProfileAgent(Agent):
    def __init__(self, profile, seed: int):
        self.profile = profile
        self.advisor = Advisor(
            PotOddsStrategy(seed=seed), FoldEquityHeuristic(), sample=True, seed=seed
        )

    def act(self, view: SeatView, rng: random.Random):
        return self.advisor.advise(view, self.profile).recommended


class MeasuredAgent(Agent):
    def __init__(self, policy: Agent):
        self.policy = policy
        self.times: list[int] = []

    def act(self, view: SeatView, rng: random.Random):
        start = perf_counter_ns()
        action = self.policy.act(view, rng)
        self.times.append(perf_counter_ns() - start)
        return action


def parametric_response(params: BotParams) -> LocalBestResponse:
    return LocalBestResponse(ParametricBotModel(params, equity_samples=EQUITY_SAMPLES), LBR_CONFIG)


def training_hands(job: Job, hero_seed: int, hand_seed: int) -> list[HandHistory]:
    players = [
        SeatedPlayer(0, HERO, StrategyAgent(PotOddsStrategy(seed=hero_seed))),
        SeatedPlayer(1, OPPONENT, job.opponent()),
    ]
    simulator = TableSimulator(
        TABLE, players, seed=hand_seed, validate=False, starting_stack=STACK_BB * TABLE.big_blind
    )
    return [redact_hole_cards(h, viewer_seat=0) for h in simulator.play(job.histories[-1])]


def measure(job, factory, seed):
    heroes = []
    opponents = []

    def hero():
        player = MeasuredAgent(factory())
        heroes.append(player)
        return player

    def opponent():
        player = job.opponent()
        opponents.append(player)
        return player

    result = duplicate_match(
        TABLE,
        [(HERO, hero), (OPPONENT, opponent)],
        job.deals,
        seed,
        starting_stack=STACK_BB * TABLE.big_blind,
    )
    gains = [
        lbr_result(h, seat, seed)[1] for seat, hands in enumerate(result.tables) for h in hands
    ]
    times = np.array([ns / 1e6 for hero in heroes for ns in hero.times])
    decisions = len(times)
    switches = sum(getattr(opp, "switches", 0) for opp in opponents)
    fallbacks = sum(getattr(a.policy, "fallbacks", 0) for a in heroes)
    return {
        "winrate": float(np.mean(gains) * 100 / TABLE.big_blind),
        "decisions": decisions,
        "p50_ms": np.median(times),
        "p95_ms": np.quantile(times, 0.95),
        "switches": switches,
        "fallbacks": fallbacks,
    }


def attack_probe(factories, prior, deals, seed):
    attackers = {
        "pot_odds_model": lambda: LocalBestResponse(PotOddsModel(), LBR_CONFIG),
        "prior_model": partial(parametric_response, prior),
    }
    gains = {}
    for name, make_hero in factories.items():
        gains[name] = {}
        for attack, make_lbr in attackers.items():
            result = lbr_match(
                make_hero,
                make_lbr,
                n_deals=deals,
                seed=seed,
                stack_bb=STACK_BB,
                big_blind=TABLE.big_blind,
            )
            gains[name][attack] = t_interval(result.per_deal * (100 / TABLE.big_blind)).as_dict()
    return gains


def evaluate(job: Job):
    with threadpool_limits(limits=1):
        hero_seed, hand_seed, match_seed, attack_seed = derive_seeds(job.target.seed, 4)
        hands = training_hands(job, hero_seed, hand_seed)
        fit = OpponentFit(job.atoms)
        prior = fit.mean(
            np.r_[np.full(job.sparse, 1 / job.sparse), np.zeros(len(job.atoms) - job.sparse)]
        )

        def pot_odds():
            return StrategyAgent(PotOddsStrategy(seed=match_seed))

        fixed = {"pot_odds": pot_odds, "prior": partial(parametric_response, prior)}
        if job.target.params is not None and job.alternative is None:
            fixed["true_params"] = partial(parametric_response, job.target.params)
        fixed_results = {name: measure(job, agent, match_seed) for name, agent in fixed.items()}
        store = ProfileStore()
        results, probes = {}, {}
        previous = 0
        evidence = fit.history_log_likelihoods(hands, 0, job.histories)
        for history, ll in zip(job.histories, evidence, strict=True):
            store.ingest_many(hands[previous:history])
            profile = store.snapshot()
            previous = history
            weights = posterior_variants(ll, job.sparse)[VARIANTS.index("dense_regularized")]
            factories = {"fold_heuristic": partial(FixedProfileAgent, profile, match_seed)}
            factories.update(
                {
                    name: partial(fitted_response, job, weights, prior, match_seed, name)
                    for name in FITTED_ARMS
                }
            )
            results[history] = {
                **fixed_results,
                **{name: measure(job, agent, match_seed) for name, agent in factories.items()},
            }
            if history == PRIMARY and job.attack_deals:
                tested = {
                    k: v
                    for k, v in (fixed | factories).items()
                    if k in ("pot_odds", "prior", *FITTED_ARMS)
                }
                probes = attack_probe(tested, prior, job.attack_deals, attack_seed)
        return {
            "name": job.target.name,
            "index": job.target.index,
            "results": results,
            "probes": probes,
        }


def fitted_response(job, weights, prior, seed, arm):
    baseline = PriorStrategy(prior) if arm == "prior_guard" else PotOddsStrategy(seed=seed)
    return PosteriorResponse(
        job.atoms, weights, baseline, LBR_CONFIG, draws=job.draws, guard=arm != "average"
    )


def summarize(rows, histories):
    scores = {}
    for history in histories:
        data = [r["results"][history] for r in rows]
        returns = {name: np.array([r[name]["winrate"] for r in data]) for name in data[0]}
        scores[history] = {
            name: {
                "gain_vs_pot_odds": t_interval(values - returns["pot_odds"]).as_dict(),
                "gain_vs_prior": t_interval(values - returns["prior"]).as_dict(),
                "below_prior": int(np.count_nonzero(values < returns["prior"])),
                "p95_target_median_ms": np.median([r[name]["p95_ms"] for r in data]),
                "switches": sum(r[name]["switches"] for r in data),
                "fallback_rate": sum(r[name]["fallbacks"] for r in data)
                / sum(r[name]["decisions"] for r in data),
            }
            for name, values in returns.items()
        }
        for name in FITTED_ARMS:
            initial = [r["results"][0][name]["winrate"] for r in rows]
            scores[history][name]["gain_vs_own_zero"] = t_interval(
                returns[name] - initial
            ).as_dict()
    return scores


def outcomes(cohorts):
    arch, control, adaptive = [
        cohorts[c]["scores"] for c in ("archetypes", "off_family", "adaptive")
    ]
    at = PRIMARY
    predictions = {
        "P1": arch[at]["prior"]["gain_vs_pot_odds"]["estimate"] > 0
        and arch[at]["average"]["gain_vs_prior"]["estimate"] < 0,
        "P2": control[at]["average"]["gain_vs_prior"]["estimate"] > 0
        and control[at]["average"]["gain_vs_own_zero"]["estimate"] > 0,
        "P3": adaptive[at]["pot_guard"]["gain_vs_prior"]["estimate"]
        > adaptive[at]["prior_guard"]["gain_vs_prior"]["estimate"],
    }
    if HISTORIES[-1] in arch:
        predictions["P4"] = arch[HISTORIES[-1]]["average"]["gain_vs_prior"]["estimate"] < 0
    advance = all(
        c[at][PRIMARY_ARM][key]["lower"] > 0
        for c in (arch, control, adaptive)
        for key in ("gain_vs_prior", "gain_vs_own_zero")
    )
    return {"predictions": predictions, "advance_primary": advance}


def run(seed, workers, quick):
    bank_seed, pop_seed, target_seed = derive_seeds([seed, 5005], 3)
    rng = np.random.default_rng(pop_seed)
    atoms, sparse = policy_bank(bank_seed, 4 if quick else 12, 6 if quick else 20)
    histories = (0, 30, 100) if quick else HISTORIES
    reps, draws, deals, probe = (1, 12, 12, 8) if quick else (2, 24, 32, 24)
    meta = run_metadata(
        seed,
        {
            "quick": quick,
            "workers": workers,
            "histories": histories,
            "draws": draws,
            "targets_per_type": reps,
            "deals": deals,
            "probe_deals": probe,
            "bank_size": len(atoms),
            "primary_arm": PRIMARY_ARM,
            "primary_history": PRIMARY,
        },
    )
    cohorts = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        groups = (
            ("archetypes", [(a, None) for a in ARCHETYPES]),
            ("off_family", [(p, None) for p in CONTROLS]),
            ("adaptive", ADAPTIVE_PAIRS),
        )
        for group_index, (name, types) in enumerate(groups):
            population = [pair for pair in types for _ in range(reps)]
            seeds = derive_seeds([target_seed, group_index], len(population))
            jobs = []
            for i, ((policy, other), sub_seed) in enumerate(zip(population, seeds, strict=True)):
                params = sample_params(policy, rng) if name != "off_family" else None
                target = Target(i, str(policy), params, sub_seed)
                alternative = (
                    Target(i, str(other), sample_params(other, rng), sub_seed) if other else None
                )
                jobs.append(
                    Job(
                        target,
                        alternative,
                        atoms,
                        sparse,
                        histories,
                        draws,
                        deals,
                        probe if i == 0 else 0,
                    )
                )
            rows = []
            for row in pool.map(evaluate, jobs):
                rows.append(row)
                print(f"Evaluated {name} target {len(rows)}/{len(jobs)}", flush=True)
            families = sorted({r["name"] for r in rows})
            cohorts[name] = {
                "targets": rows,
                "scores": summarize(rows, histories),
                "families": {
                    f: summarize([r for r in rows if r["name"] == f], (0, PRIMARY))[PRIMARY]
                    for f in families
                },
            }
    return {"metadata": meta, "cohorts": cohorts, **outcomes(cohorts)}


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
    path = args.out or RESULTS_ROOT / "phase3" / "holdem_response_evaluation" / "report.json"
    if args.seed == 2026 and path.exists():
        parser.error("the registered result already exists")
    print(f"Saved {save_json(run(args.seed, args.workers, args.quick), path)}", flush=True)


if __name__ == "__main__":
    main()
