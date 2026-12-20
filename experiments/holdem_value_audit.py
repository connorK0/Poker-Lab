"""Audit the heads-up local best-response action values on matched continuations.

The simulator's opponent plays the exact parameterized range table used by the
known-policy scorer. Draw fresh private cards from that policy's conditional range
given the visible prefix. Replay the prefix and deal the same cards and random seed
under each candidate action. Contrast real continuation play with a checkdown
control that mirrors the scorer's assumptions. Score the known policy, the fitted
100-hand mixture and the same mixture at zero hands before any rollout is drawn.

Take the first hero decision with a legal raise on the requested street, one street
per source hand. Use check/call as the reference, and score distinct legal actions
from the standard LBR menu. Aggregate matched gaps, signed errors, and the returns
of each scorer's recommendation across held-out opponent draws.

Registered predictions for seed 2026, based on development seeds 98 and 99:
P1. The known scorer's mean flop gain over check/call is smaller in natural play
    than in the checkdown control.
P2. In natural play, known-policy choices earn more on average than fitted choices.
P3. In natural flop play, the known scorer's mean signed error for pot-size bets
    exceeds the error for half-pot bets.

Run with ``python -m experiments.holdem_value_audit --seed 2026 --workers 4``.
"""

from __future__ import annotations

import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.common import RESULTS_ROOT, derive_seeds, positive_int, run_metadata, save_json
from experiments.holdem_fit_followup import VARIANTS, policy_bank, posterior_variants
from experiments.holdem_opponent_fit import (
    EQUITY_SAMPLES,
    FLOP_SAMPLE,
    LBR_ACTIONS,
    STACK_BB,
    TABLE,
)
from poker_lab.bots import ARCHETYPES, sample_params
from poker_lab.bots.params import BotParams
from poker_lab.engine.agent import Agent, Decision, DecisionKind, clamp_raise
from poker_lab.engine.simulator import SeatedPlayer, TableSimulator
from poker_lab.evaluation.intervals import t_interval
from poker_lab.exploit.lbr.agent import POT_FRACTIONS, LBRConfig, LocalBestResponse, to_decision
from poker_lab.exploit.lbr.equity import EquityCache, blocked_mask, cards_to_ids, combo_cards
from poker_lab.exploit.lbr.models import ParametricBotModel, RangeModelStrategy, Situation
from poker_lab.exploit.lbr.opponent_fit import OpponentFit
from poker_lab.exploit.lbr.posterior_response import systematic_members
from poker_lab.exploit.lbr.state import HeadsUpTracker
from poker_lab.schema import FULL_DECK, Action, SeatView, Street, redact_hole_cards
from poker_lab.schema.positions import seat_order_from_button
from poker_lab.strategy import PotOddsStrategy, StrategyAgent

HERO, VILLAIN = 0, 1
STREETS = (Street.FLOP, Street.RIVER)
LBR = LBRConfig(actions=LBR_ACTIONS, flop_sample=FLOP_SAMPLE)
MODES = ("play", "checkdown")
SCORERS = ("known", "fitted", "unfitted")
REFERENCE = Decision.check_call()


class Capture(Agent):
    def __init__(self, seed):
        self.policy = pot_odds(seed)
        self.street = STREETS[0]
        self.spot: SeatView | None = None

    def act(self, view, rng):
        if self.spot is None and view.public.street is self.street and view.legal.can_bet_or_raise:
            self.spot = view
        return self.policy.act(view, rng)


class Replay(Agent):
    """Reproduce this seat's public prefix, then follow the assigned continuation."""

    def __init__(
        self,
        prior: tuple[Action, ...],
        policy: Agent,
        *,
        pivot=None,
        forced=None,
        checkdown=False,
        respond=False,
        play_through=Street.RIVER,
    ):
        self.prior = iter(prior)
        self.policy = policy
        self.pivot = pivot
        self.forced = forced
        self.checkdown = checkdown
        self.respond = respond
        self.play_through = play_through
        self.used_pivot = False

    def act(self, view, rng):
        previous = next(self.prior, None)
        if previous is not None:
            if view.public.street is not previous.street:
                raise ValueError("replayed decision reached the wrong street")
            return to_decision(previous)
        if self.pivot is not None and not self.used_pivot:
            spot = self.pivot
            if (
                view.public.actions != spot.public.actions
                or view.public.board != spot.public.board
                or view.public.stacks != spot.public.stacks
                or view.public.street_bets != spot.public.street_bets
                or view.public.pot != spot.public.pot
                or view.hole_cards != spot.hole_cards
                or view.legal != spot.legal
            ):
                raise ValueError("replay reached a different hero decision")
            self.used_pivot = True
            return self.forced
        if self.checkdown:
            if self.respond:
                self.respond = False
                if self.policy.act(view, rng).kind is DecisionKind.FOLD:
                    return Decision.fold()
            return REFERENCE
        if view.public.street.board_size > self.play_through.board_size:
            return REFERENCE
        return self.policy.act(view, rng)


def pot_odds(seed):
    return StrategyAgent(PotOddsStrategy(seed=seed))


def opponent(model):
    return StrategyAgent(RangeModelStrategy(model, flop_sample=FLOP_SAMPLE))


def table(hero, villain, seed, *, button=None, starting_stacks=STACK_BB * TABLE.big_blind):
    return TableSimulator(
        TABLE,
        [SeatedPlayer(HERO, "hero", hero), SeatedPlayer(VILLAIN, "opponent", villain)],
        seed=seed,
        button_seat=button,
        starting_stack=starting_stacks,
        validate=False,
    )


def exact_range(spot: SeatView, model: ParametricBotModel, equity: EquityCache) -> np.ndarray:
    """Condition private cards on exact concrete opponent actions and known blockers."""
    live = ~blocked_mask(cards_to_ids((*spot.hole_cards, *spot.public.board)))
    weights = live.astype(float)
    for point in HeadsUpTracker(spot.public).replay():
        if point.action.seat == spot.seat:
            continue
        s = Situation(point.public, point.action.seat, point.legal, live, equity)
        masses = {d: np.maximum(p, 0.0) for d, p in model.table(s)}
        taken = to_decision(point.action)
        if taken not in masses:
            raise ValueError("observed action has no mass under the generating policy")
        total = sum(masses.values())
        conditional = np.divide(masses[taken], total, out=np.zeros_like(weights), where=total > 0)
        weights *= conditional
        normalizer = weights.sum()
        if normalizer <= 0:
            raise ValueError("observed prefix has zero probability under the generating policy")
        weights /= normalizer
    return weights / weights.sum()


def sampled_deck(spot, combo, rng):
    holes = {HERO: spot.hole_cards, VILLAIN: combo_cards(int(combo))}
    order = seat_order_from_button(holes, spot.public.button_seat)
    fixed = tuple(card for seat in order for card in holes[seat]) + spot.public.board
    tail = [card for card in FULL_DECK if card not in fixed]
    rng.shuffle(tail)
    return (*fixed, *tail)


def replay_hand(
    spot, action, deck, seed, truth, *, checkdown=False, play_through=Street.RIVER, hero=pot_odds
):
    """Play real betting through a specified street, then check or call to the river.

    ``hero(seed)`` builds the player that finishes the hero's hand.
    """
    prefix = [a for a in spot.public.actions if a.action_type.is_decision]
    actor = Replay(
        tuple(a for a in prefix if a.seat == HERO),
        hero(seed),
        pivot=spot,
        forced=action,
        checkdown=checkdown,
        play_through=play_through,
    )
    villain = Replay(
        tuple(a for a in prefix if a.seat == VILLAIN),
        opponent(truth),
        checkdown=checkdown,
        respond=action.kind is DecisionKind.BET_RAISE,
        play_through=play_through,
    )
    starting_stacks = {seat.seat: seat.starting_stack for seat in spot.public.seats}
    hand = table(
        actor, villain, seed, button=spot.public.button_seat, starting_stacks=starting_stacks
    ).play_hand(deck)
    if not actor.used_pivot:
        raise ValueError("replay ended before the selected decision")
    return hand


def rollout(spot, action, deck, seed, truth, *, checkdown=False, play_through=Street.RIVER):
    """The hero's net result in big blinds on one replayed continuation."""
    hand = replay_hand(
        spot, action, deck, seed, truth, checkdown=checkdown, play_through=play_through
    )
    return hand.net_results()[HERO] / TABLE.big_blind


def action_label(spot, action):
    if action.kind is not DecisionKind.BET_RAISE:
        return action.kind.value
    if action.to_amount == spot.legal.max_raise_to:
        return "all_in"
    pub, legal = spot.public, spot.legal
    sizes = {
        size: clamp_raise(legal, pub.max_street_bet + f * (pub.pot + legal.call_amount))
        for size, f in POT_FRACTIONS.items()
        if size in ("half", "pot")
    }
    if sizes["half"] == sizes["pot"]:
        return "shared_min_raise"
    return next(size for size, amount in sizes.items() if amount == action.to_amount)


def predict(spot, policies, equity):
    scores = [
        dict(LocalBestResponse(model, LBR).scores(spot, extra=(), equity=equity))
        for model, _ in policies
    ]
    return {
        a: sum(w * v[a] for v, (_, w) in zip(scores, policies, strict=True)) / TABLE.big_blind
        for a in scores[0]
    }


def audit_spot(spot, truth, scorers, rolls, seed):
    equity = EquityCache(flop_sample=FLOP_SAMPLE)
    scores = {name: predict(spot, models, equity) for name, models in scorers.items()}
    actions = tuple(scores["known"])
    ref = actions.index(REFERENCE)
    predicted = {k: np.array([v[a] - v[REFERENCE] for a in actions]) for k, v in scores.items()}
    action_labels = [action_label(spot, a) for a in actions]
    rng, deck_rng = np.random.default_rng(seed), random.Random(seed)
    posterior = exact_range(spot, truth, equity)
    combos = rng.choice(len(posterior), size=rolls, p=posterior)
    seeds = derive_seeds(seed, rolls)
    values = {m: np.empty((rolls, len(actions))) for m in MODES}
    for i, (combo, sub_seed) in enumerate(zip(combos, seeds, strict=True)):
        deck = sampled_deck(spot, combo, deck_rng)
        for j, a in enumerate(actions):
            for mode in MODES:
                values[mode][i, j] = rollout(
                    spot, a, deck, sub_seed, truth, checkdown=mode == "checkdown"
                )
    return {
        "street": spot.public.street.value,
        "actions": action_labels,
        "ref": ref,
        "facing_bet": spot.legal.can_fold,
        "pot_bb": spot.public.pot / TABLE.big_blind,
        "predicted": predicted,
        "rollouts": values,
    }


@dataclass(frozen=True)
class Job:
    label: str
    parameters: BotParams
    atoms: tuple[BotParams, ...]
    sparse: int
    seed: int
    histories: int
    spots: int
    rolls: int
    draws: int


def evaluate(job):
    history_seed, spot_seed, roll_seed = derive_seeds(job.seed, 3)
    truth = ParametricBotModel(job.parameters, equity_samples=EQUITY_SAMPLES)
    with threadpool_limits(limits=1):
        history = table(pot_odds(history_seed), opponent(truth), history_seed)
        hands = [redact_hole_cards(h, viewer_seat=HERO) for h in history.play(job.histories)]
        fit = OpponentFit(job.atoms)
        evidence = next(fit.history_log_likelihoods(hands, HERO, (job.histories,)))
        weights = posterior_variants(evidence, job.sparse)[VARIANTS.index("dense_regularized")]
        priors = {"fitted": weights, "unfitted": np.full(len(job.atoms), 1 / len(job.atoms))}
        scorers = {"known": [(truth, 1.0)]}
        for name, prior in priors.items():
            indices, weights = systematic_members(prior, job.draws)
            scorers[name] = [(fit.models[i], w) for i, w in zip(indices, weights, strict=True)]
        capture = Capture(spot_seed)
        source = table(capture, opponent(truth), spot_seed)
        rows = []
        for q, seed in enumerate(derive_seeds(roll_seed, job.spots * len(STREETS))):
            capture.street = STREETS[q % len(STREETS)]
            capture.spot = None
            for _ in range(512):
                source.play_hand()
                if capture.spot is not None:
                    break
            if capture.spot is None:
                raise ValueError(f"no eligible {capture.street} spot for {job.label}")
            rows.append(audit_spot(capture.spot, truth, scorers, job.rolls, seed))
    return {"name": job.label, "spots": rows}


def interval(values):
    return t_interval(values).as_dict()


def evaluate_spot(row, mode):
    values = row["rollouts"][mode]
    ref = row["ref"]
    gains = (values - values[:, ref, None]).mean(axis=0)
    parts = np.array_split(values, 2)
    ranking_pairs = []
    for a, b in combinations(range(values.shape[1]), 2):
        diff = values[:, a] - values[:, b]
        split = [np.sign((x[:, a] - x[:, b]).mean()) for x in parts]
        iv = t_interval(diff)
        if split[0] == split[1] and (iv.lower > 0 or iv.upper < 0):
            ranking_pairs.append((a, b, split[0]))
    models = {}
    for model, predicted in row["predicted"].items():
        best = int(np.argmax(predicted))
        rollout_edge = np.mean(
            [
                test[:, int(np.argmax(train.mean(axis=0)))].mean() - test[:, best].mean()
                for train, test in (parts, parts[::-1])
            ]
        )
        models[model] = {
            "chosen": best,
            "gain": gains[best],
            "realized": values[:, best].mean(),
            "errors": predicted - gains,
            "rollout_selector_edge": rollout_edge,
            "rank_hits": sum(
                np.sign(predicted[a] - predicted[b]) == sign for a, b, sign in ranking_pairs
            ),
        }
    return {"pairs": len(ranking_pairs), "models": models}


def summarize(rows):
    summary = {}
    for street in (*map(str, STREETS), "all"):
        summary[street] = {}
        for mode in MODES:
            opponents = [
                [(r, evaluate_spot(r, mode)) for r in t["spots"] if street in ("all", r["street"])]
                for t in rows
            ]
            report = {
                "spots": sum(map(len, opponents)),
                "pairs": sum(d["pairs"] for spots in opponents for _, d in spots),
                "scores": {},
            }
            for name in SCORERS:
                selection = [[d["models"][name] for _, d in spots] for spots in opponents]
                stats = {
                    key: interval([np.mean([s[key] for s in ss]) for ss in selection])
                    for key in ("gain", "rollout_selector_edge")
                }
                stats["rank_hits"] = sum(s["rank_hits"] for ss in selection for s in ss)
                biases = {}
                for label in ("fold", "half", "pot", "all_in", "shared_min_raise"):
                    by_target = []
                    for spots in opponents:
                        errors = [
                            d["models"][name]["errors"][i]
                            for r, d in spots
                            for i, a in enumerate(r["actions"])
                            if a == label
                        ]
                        if errors:
                            by_target.append(float(np.mean(errors)))
                    if by_target:
                        biases[label] = interval(by_target)
                report["scores"][name] = {**stats, "bias": biases}
            for a, b in (("known", "fitted"), ("fitted", "unfitted")):
                report[f"{a}_vs_{b}"] = interval(
                    [
                        np.mean(
                            [
                                d["models"][a]["realized"] - d["models"][b]["realized"]
                                for _, d in spots
                            ]
                        )
                        for spots in opponents
                    ]
                )
            summary[street][mode] = report
    return summary


def run(seed, workers, quick):
    bank_seed, pop_seed, job_seed = derive_seeds([seed, 5007], 3)
    reps, hands, spots, rolls, draws = (1, 30, 2, 10, 8) if quick else (2, 100, 5, 32, 24)
    atoms, sparse = policy_bank(bank_seed, 4 if quick else 12, 6 if quick else 20)
    rng = np.random.default_rng(pop_seed)
    pop = [a for a in ARCHETYPES for _ in range(reps)]
    meta = run_metadata(
        seed,
        {
            "workers": workers,
            "quick": quick,
            "fit_hands": hands,
            "spots_per_street": spots,
            "rollouts_per_spot": rolls,
            "draws": draws,
            "bank_size": len(atoms),
            "streets": STREETS,
        },
    )
    jobs = [
        Job(str(a), sample_params(a, rng), atoms, sparse, s, hands, spots, rolls, draws)
        for a, s in zip(pop, derive_seeds(job_seed, len(pop)), strict=True)
    ]
    targets = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(evaluate, jobs):
            targets.append(result)
            print(f"Audited opponent {len(targets)}/{len(jobs)}", flush=True)
    scores = summarize(targets)
    flop = scores["flop"]
    natural = flop["play"]["scores"]["known"]
    predictions = {
        "P1": natural["gain"]["estimate"]
        < flop["checkdown"]["scores"]["known"]["gain"]["estimate"],
        "P2": scores["all"]["play"]["known_vs_fitted"]["estimate"] > 0,
        "P3": natural["bias"]["pot"]["estimate"] > natural["bias"]["half"]["estimate"],
    }
    return {"metadata": meta, "scores": scores, "targets": targets, "predictions": predictions}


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
    path = args.out or RESULTS_ROOT / "phase3" / "holdem_value_audit" / "report.json"
    if args.seed == 2026 and path.exists():
        parser.error("the registered result already exists")
    print(f"Saved {save_json(run(args.seed, args.workers, args.quick), path)}", flush=True)


if __name__ == "__main__":
    main()
