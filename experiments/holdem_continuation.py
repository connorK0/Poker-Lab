"""Compare flop action values with more of the betting played out.

At a flop decision, score half-pot, pot-size, all-in, check/call and fold where
legal. Compare the known-policy shallow estimate with rollouts that play out
the flop or the flop and turn before checking down. For each candidate, replay
the same conditionally sampled deck and random seed at each betting depth and
under the audit's shallow checkdown control. Add the mean difference from
checkdown to the known-policy score as a paired correction. Full natural play
is the target. Choose a move on one half of the draws and score it on the other,
then swap. Score the shallow choice on the same draws.

The registered seed-2026 run draws three independent opponents per archetype.
It samples two free-check and two facing-bet flop decisions per opponent at
each of 100/100, 20/180, and 180/20 bb. Use 32 independent conditional draws
per decision and pair the decks and seeds across actions and continuations.
Calculate the mean selected gain over check/call and mean absolute error on
distinct half-pot and pot-size raises. Average within opponents before
forming paired 95% t intervals across opponents.

Registered predictions, informed by quick seeds 98 and 99:
P1. The paired flop correction improves mean chosen-action gain over shallow.
P2. The turn correction has higher mean sizing error than the flop correction.
P3. The turn correction does not improve mean chosen-action gain over flop.

Advance the flop correction only if its gain interval is strictly positive
and its sizing-error gap interval strictly negative against shallow. Advance
turn only after flop qualifies and the same rule holds against flop. If no
correction qualifies, retain shallow for live play. The full natural replays
remain the ground-truth target for a separate training-label stability check.

Run with ``python -m experiments.holdem_continuation --seed 2026 --workers 4``.
"""

from __future__ import annotations

import argparse
import random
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
    REFERENCE,
    VILLAIN,
    action_label,
    exact_range,
    interval,
    opponent,
    pot_odds,
    predict,
    rollout,
    sampled_deck,
    table,
)
from poker_lab.bots import ARCHETYPES, sample_params
from poker_lab.bots.params import BotParams
from poker_lab.engine.agent import Agent
from poker_lab.exploit.lbr.equity import EquityCache
from poker_lab.exploit.lbr.models import ParametricBotModel
from poker_lab.schema import SeatView, Street

DEPTHS = {"flop": Street.FLOP, "turn": Street.TURN, "natural": Street.RIVER}
SCORERS = ("shallow", "flop", "turn")
COMPARISONS = (("flop", "shallow"), ("turn", "shallow"), ("turn", "flop"))
STARTING_STACKS = ((200, 200), (40, 360), (360, 40))


class CaptureFlop(Agent):
    """Capture the first actionable flop spot matching the requested betting state."""

    def __init__(self, seed: int, *, facing_bet: bool) -> None:
        self.policy = pot_odds(seed)
        self.facing_bet = facing_bet
        self.spot: SeatView | None = None

    def act(self, view, rng):
        if (
            self.spot is None
            and view.public.street is Street.FLOP
            and view.legal.can_bet_or_raise
            and view.legal.can_fold == self.facing_bet
        ):
            self.spot = view
        return self.policy.act(view, rng)


def compare_values(labels, reference, shallow, paths):
    """Compare split-sample selected gains and held-out sizing errors in bb."""
    rows = {name: values - values[:, [reference]] for name, values in paths.items()}
    middle = len(rows["natural"]) // 2
    size_cols = [i for i, name in enumerate(labels) if name in ("half", "pot")]
    gains = {name: [] for name in SCORERS}
    errors = {name: [] for name in SCORERS}
    for train, test in ((slice(middle), slice(middle, None)), (slice(middle, None), slice(middle))):
        target = rows["natural"][test].mean(axis=0)
        scores = {"shallow": shallow}
        for depth in ("flop", "turn"):
            scores[depth] = shallow + (rows[depth][train] - rows["checkdown"][train]).mean(axis=0)
        for name in SCORERS:
            values = scores[name]
            gains[name].append(target[int(np.argmax(values))])
            errors[name].append(np.abs(values[size_cols] - target[size_cols]))
    return {
        "gain": {name: float(np.mean(gains[name])) for name in SCORERS},
        "error": {name: float(np.mean(errors[name])) if size_cols else None for name in SCORERS},
    }


def compare_spot(spot, truth, rolls, seed):
    equity = EquityCache(flop_sample=FLOP_SAMPLE)
    scores = predict(spot, [(truth, 1.0)], equity)
    actions = tuple(scores)
    reference = actions.index(REFERENCE)
    labels = [action_label(spot, action) for action in actions]
    shallow = np.array([scores[a] - scores[REFERENCE] for a in actions])
    posterior = exact_range(spot, truth, equity)
    combos = np.random.default_rng(seed).choice(len(posterior), size=rolls, p=posterior)
    deck_rng = random.Random(seed)
    paths = {name: np.empty((rolls, len(actions))) for name in DEPTHS}
    paths["checkdown"] = np.empty_like(paths["natural"])
    for i, (combo, branch_seed) in enumerate(zip(combos, derive_seeds(seed, rolls), strict=True)):
        deck = sampled_deck(spot, combo, deck_rng)
        for j, action in enumerate(actions):
            paths["checkdown"][i, j] = rollout(
                spot, action, deck, branch_seed, truth, checkdown=True
            )
            for name, street in DEPTHS.items():
                paths[name][i, j] = rollout(
                    spot, action, deck, branch_seed, truth, play_through=street
                )
    return {
        "facing_bet": spot.legal.can_fold,
        "starting_stacks": [seat.starting_stack for seat in spot.public.seats],
        "labels": labels,
        **compare_values(labels, reference, shallow, paths),
    }


@dataclass(frozen=True)
class Job:
    label: str
    params: BotParams
    seed: int
    spots: int
    rolls: int


def evaluate(job: Job):
    truth = ParametricBotModel(job.params, equity_samples=EQUITY_SAMPLES)
    rows = []
    strata = [(stacks, facing_bet) for stacks in STARTING_STACKS for facing_bet in (False, True)]
    seeds = derive_seeds(job.seed, len(strata))
    with threadpool_limits(limits=1):
        for (stacks, facing_bet), seed in zip(strata, seeds, strict=True):
            source_seed, *roll_seeds = derive_seeds(seed, job.spots + 1)
            hero = CaptureFlop(source_seed, facing_bet=facing_bet)
            source = table(
                hero,
                opponent(truth),
                source_seed,
                starting_stacks=dict(zip((HERO, VILLAIN), stacks, strict=True)),
            )
            for roll_seed in roll_seeds:
                hero.spot = None
                for _ in range(512):
                    source.play_hand()
                    if hero.spot is not None:
                        break
                if hero.spot is None:
                    raise ValueError(
                        f"no eligible flop spot for {job.label}, {stacks}, {facing_bet}"
                    )
                rows.append(compare_spot(hero.spot, truth, job.rolls, roll_seed))
    return {"name": job.label, "spots": rows}


def summarize(targets):
    """Keep the independent unit at the opponent, including for paired gaps."""
    summary = {}
    for name, facing_bet in (("all", None), ("free_check", False), ("facing_bet", True)):
        groups = [
            [r for r in t["spots"] if facing_bet is None or r["facing_bet"] == facing_bet]
            for t in targets
        ]
        gain = {
            m: [float(np.mean([r["gain"][m] for r in rows])) for rows in groups] for m in SCORERS
        }
        error_groups = [[r for r in rows if r["error"]["shallow"] is not None] for rows in groups]
        error = {
            m: [float(np.mean([r["error"][m] for r in rows])) for rows in error_groups if rows]
            for m in SCORERS
        }
        summary[name] = {
            "spots": sum(map(len, groups)),
            "sizing_spots": sum(map(len, error_groups)),
            "gain": {m: interval(v) for m, v in gain.items()},
            "error": {m: interval(v) for m, v in error.items()},
            "gain_gaps": {
                f"{a}_minus_{b}": interval(np.subtract(gain[a], gain[b])) for a, b in COMPARISONS
            },
            "error_gaps": {
                f"{a}_minus_{b}": interval(np.subtract(error[a], error[b])) for a, b in COMPARISONS
            },
        }
    return summary


def run(seed, workers, quick):
    reps, spots, rolls = (1, 1, 12) if quick else (3, 2, 32)
    pop_seed, job_seed = derive_seeds([seed, 9811], 2)
    rng = np.random.default_rng(pop_seed)
    archetypes = tuple(ARCHETYPES) * reps
    jobs = [
        Job(str(a), sample_params(a, rng), s, spots, rolls)
        for a, s in zip(archetypes, derive_seeds(job_seed, len(archetypes)), strict=True)
    ]
    targets = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(evaluate, jobs):
            targets.append(result)
            print(f"Compared opponent {len(targets)}/{len(jobs)}", flush=True)
    config = {"workers": workers, "quick": quick, "reps": reps, "spots": spots, "rolls": rolls}
    summary = summarize(targets)
    gain = summary["all"]["gain_gaps"]
    error = summary["all"]["error_gaps"]
    checks = {
        "P1": gain["flop_minus_shallow"]["estimate"] > 0,
        "P2": error["turn_minus_flop"]["estimate"] > 0,
        "P3": gain["turn_minus_flop"]["estimate"] <= 0,
    }
    selected = "shallow"
    for candidate, incumbent in (("flop", "shallow"), ("turn", "flop")):
        key = f"{candidate}_minus_{incumbent}"
        if gain[key]["lower"] > 0 and error[key]["upper"] < 0:
            selected = candidate
        else:
            break
    return {
        "metadata": run_metadata(seed, config),
        "summary": summary,
        "predictions": checks,
        "selected": selected,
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
    path = args.out or RESULTS_ROOT / "phase3" / "holdem_continuation" / "report.json"
    if args.seed == 2026 and path.exists():
        parser.error("the registered result already exists")
    print(f"Saved {save_json(run(args.seed, args.workers, args.quick), path)}", flush=True)


if __name__ == "__main__":
    main()
