"""Pilot a betting network trained on replayed action values.

Simulate heads-up hands between a pot-odds hero and archetype opponents drawn from the
Phase 1 parameter families. Each source hand deals a random split of 200 bb, as in the
practice page's matches, with at least 10 bb per seat. Capture the hero's first decision
with a legal raise on a street chosen at random. Label fold, half-pot, pot-size and
all-in, where legal and distinct, by their natural-play gain over check or call on 32
draws shared across actions, with all-ins before the river scored at equity (Step 57).
After the labeled action the hero plays pot odds, so a label values one deviation from
pot odds against that opponent.

A compact MLP sees the hero's cards only through equity against a random hand and simple
card features, plus the board texture, bets, stacks, position and a summary of the
action so far. It predicts the four gains. Training, validation and test opponents are
disjoint parameter draws. On each test decision, score each chooser's action on 64 new
draws: the network, the practice page's computed opponent (policy averaging over its
fixed bank, falling back to pot odds), pot odds itself, and the shallow look-ahead that
knows the opponent's true policy. An oracle that chooses on half of the draws and is
scored on the other half shows how much is available. Average within test opponents
before forming 95% t intervals across them.

The registered seed-2026 run trains on 40 opponents (8 per archetype) with 60 decisions
each, stops early on 10 validation opponents with 60 decisions each, and tests on 25 new
opponents (5 per archetype) with 24 decisions each. The network averages five MLPs with
two hidden layers of 64 that differ only in initialization and batch order. A second
ensemble trains on every other training opponent to show whether more opponents help.
Both the training target and the test score value one deviation from pot odds in natural
play, while the computed opponent's look-ahead assumes a checkdown after the decision.

Registered predictions, informed by development seeds 98 and 99, each judged by its
point estimate:
P1. The network's choices gain more over check or call than the computed opponent's.
P2. The look-ahead that knows each opponent's true policy gains more than the network.
P3. Training on half of the opponents changes the network's gain by less than 0.25 bb.
P4. The network explains less than 60% of the variance of the test labels.

Advance the network to full-match qualification (Section 3, step 3) only if its paired
gains over the computed opponent and over pot odds both have lower 95% bounds above zero.
Otherwise keep the computed opponent and revisit the labels and features. Matches in
which the network makes every decision are the next test, because here it makes one.

Run with ``python -m experiments.holdem_betting_model --seed 2026 --workers 4``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.common import (
    REPO_ROOT,
    RESULTS_ROOT,
    derive_seeds,
    positive_int,
    run_metadata,
    save_json,
)
from experiments.holdem_label_stability import replay_values
from experiments.holdem_value_audit import (
    EQUITY_SAMPLES,
    HERO,
    LBR,
    REFERENCE,
    TABLE,
    VILLAIN,
    action_label,
    interval,
    opponent,
    pot_odds,
    predict,
    table,
)
from poker_lab.bots import ARCHETYPES, sample_params
from poker_lab.bots.archetypes import policy_bank
from poker_lab.bots.params import BotParams
from poker_lab.engine.agent import Agent
from poker_lab.exploit.lbr.agent import LocalBestResponse
from poker_lab.exploit.lbr.equity import EquityCache, blocked_mask, cards_to_ids, combo_index
from poker_lab.exploit.lbr.models import ParametricBotModel
from poker_lab.exploit.lbr.posterior_response import PosteriorResponse, choose_deviation
from poker_lab.schema import ActionType, SeatView, Street
from poker_lab.strategy.baselines import PotOddsStrategy

HEADS = ("fold", "half", "pot", "all_in")
STREETS = (Street.PREFLOP, Street.FLOP, Street.TURN, Street.RIVER)
TOTAL_BB, MIN_BB = 200, 10
SOURCE_HANDS = 500
CHOOSERS = ("network", "computed", "pot_odds", "known", "oracle")
GAPS = (
    ("network", "computed"),
    ("network", "pot_odds"),
    ("known", "network"),
    ("oracle", "network"),
)
AGGRESSIVE = (ActionType.BET, ActionType.RAISE)
CACHE = REPO_ROOT / "experiments" / "cache" / "holdem_betting_model"
ENSEMBLE = 5


class CaptureStreet(Agent):
    """Capture the hero's first decision with a legal raise on one street."""

    def __init__(self, seed: int, street: Street, policy=pot_odds) -> None:
        self.policy = policy(seed)
        self.street = street
        self.spot: SeatView | None = None

    def act(self, view, rng):
        if self.spot is None and view.public.street is self.street and view.legal.can_bet_or_raise:
            self.spot = view
        return self.policy.act(view, rng)


def source_spot(truth, rng, policy=pot_odds):
    """Deal a fresh stack split each hand until the hero meets a raise decision on a street.

    A ``policy`` that never gets there hands over to pot odds for the same street.
    """
    street = STREETS[int(rng.integers(len(STREETS)))]
    big_blind = TABLE.big_blind
    for player in (policy,) if policy is pot_odds else (policy, pot_odds):
        hero = CaptureStreet(int(rng.integers(2**32)), street, player)
        for _ in range(SOURCE_HANDS):
            hero_bb = int(rng.integers(MIN_BB, TOTAL_BB - MIN_BB + 1))
            stacks = {HERO: hero_bb * big_blind, VILLAIN: (TOTAL_BB - hero_bb) * big_blind}
            seed, button = int(rng.integers(2**32)), int(rng.integers(2))
            table(hero, opponent(truth), seed, button=button, starting_stacks=stacks).play_hand()
            if hero.spot is not None:
                return hero.spot
    raise ValueError(f"no {street.value} raise decision in {SOURCE_HANDS} hands")


def board_texture(cards):
    ranks = sorted("23456789TJQKA".index(c[0]) + 2 for c in cards)
    suits = [c[1] for c in cards]
    return (
        max(ranks, default=0) / 14,
        float(len(ranks) - len(set(ranks))),
        float(max((suits.count(s) for s in set(suits)), default=0)),
        (max(ranks) - min(ranks)) / 12 if ranks else 0.0,
    )


def hand_equity(view, equity):
    """The hero's equity against one uniformly random hand, before or after the flop."""
    own = cards_to_ids(view.hole_cards)
    hero = combo_index(*own)
    board = tuple(cards_to_ids(view.public.board))
    if board:
        return float(equity.equity_vs_random(board)[hero])
    live = ~blocked_mask(own)
    return float(equity.equity_vs_combos(hero, ())[live].mean())


def features(view, equity) -> np.ndarray:
    """Only the actor's cards and public information: no opponent identity or hidden cards."""
    pub, legal = view.public, view.legal
    bb = TABLE.big_blind
    me = pub.index_of(view.seat)
    hero_stack, villain_stack = pub.stacks[me], pub.stacks[1 - me]
    pot_after = pub.pot + legal.call_amount
    raises = [a for a in pub.actions if a.action_type in AGGRESSIVE]
    last = raises[-1].seat if raises else None
    ranks = sorted(("23456789TJQKA".index(c[0]) + 2 for c in view.hole_cards), reverse=True)
    return np.array(
        [
            *(float(pub.street is s) for s in STREETS),
            float(pub.button_seat == view.seat),
            float(legal.can_fold),
            np.log1p(pub.pot / bb),
            np.log1p(legal.call_amount / bb),
            legal.call_amount / pot_after,
            np.log1p(hero_stack / bb),
            np.log1p(villain_stack / bb),
            np.log1p(min(hero_stack, villain_stack) / pot_after),
            np.log1p(legal.max_raise_to / bb),
            hand_equity(view, equity),
            ranks[0] / 14,
            ranks[1] / 14,
            float(view.hole_cards[0][1] == view.hole_cards[1][1]),
            float(ranks[0] == ranks[1]),
            *board_texture(pub.board),
            sum(a.seat == view.seat for a in raises),
            sum(a.seat != view.seat for a in raises),
            sum(a.street is pub.street for a in raises),
            float(last == view.seat),
            float(last is not None and last != view.seat),
        ],
        dtype=np.float32,
    )


def heads_of(spot, action):
    """The network heads that value an action; a shared minimum raise feeds both raise heads."""
    if action == REFERENCE:
        return ()
    label = action_label(spot, action)
    return ("half", "pot") if label == "shared_min_raise" else (label,)


def head_targets(heads, gains):
    target = np.zeros(len(HEADS), dtype=np.float32)
    mask = np.zeros(len(HEADS), dtype=bool)
    for names, gain in zip(heads, gains, strict=True):
        for name in names:
            target[HEADS.index(name)] = gain
            mask[HEADS.index(name)] = True
    return target, mask


def computed_values(engine, baseline, view):
    """Each bank policy's look-ahead value of every candidate action: (actions, values)."""
    equity = EquityCache(flop_sample=engine.config.flop_sample)
    extra = tuple(o.decision for o in baseline.options)
    rows = [dict(m.scores(view, extra=extra, equity=equity)) for m in engine.members]
    candidates = tuple(rows[0])
    return candidates, np.asarray([[row[a] for a in candidates] for row in rows])


def computed_choice(engine, baseline, view):
    """The practice page's computed opponent: one action, or the pot-odds fallback mixture."""
    candidates, values = computed_values(engine, baseline, view)
    reference = sum(
        o.probability * values[:, candidates.index(o.decision)] for o in baseline.options
    )
    choice = choose_deviation(engine.weights, values - reference[:, None], guard=engine.guard)
    if choice is None:
        return {o.decision: o.probability for o in baseline.options}
    return {candidates[choice]: 1.0}


def practice_engine():
    """The computed opponent exactly as the practice page builds it (its baseline is unused)."""
    atoms, _ = policy_bank(2026, 12, 20)
    weights = np.full(len(atoms), 1 / len(atoms))
    return PosteriorResponse(atoms, weights, PotOddsStrategy(seed=0), LBR, draws=24, guard=False)


@dataclass(frozen=True)
class Job:
    role: str
    label: str
    params: BotParams
    seed: int
    decisions: int
    draws: int


def menu(spot, truth):
    """The standard candidates: fold, check/call, half-pot, pot-size and all-in, deduplicated."""
    return list(LocalBestResponse(truth, LBR).candidates(spot))


def paired_gains(results, actions):
    return results - results[:, [actions.index(REFERENCE)]]


def label_training(spot, truth, draws, seed):
    actions = menu(spot, truth)
    gains = paired_gains(replay_values(spot, truth, actions, draws, seed)["allin_ev"], actions)
    target, mask = head_targets([heads_of(spot, a) for a in actions], gains.mean(axis=0))
    return {"target": target, "mask": mask}


def label_test(spot, truth, engine, draws, seed):
    """Every chooser's action as a distribution over actions, scored on independent draws."""
    equity = EquityCache(flop_sample=LBR.flop_sample)
    options = menu(spot, truth)
    baseline = PotOddsStrategy(seed=seed).action_distribution(spot)
    actions = list(options)
    for option in baseline.options:
        if option.decision not in actions:
            actions.append(option.decision)
    known = predict(spot, [(truth, 1.0)], equity)
    choices = {
        "computed": computed_choice(engine, baseline, spot),
        "pot_odds": {o.decision: o.probability for o in baseline.options},
        "known": {max(known, key=known.get): 1.0},
    }
    gains = paired_gains(replay_values(spot, truth, actions, draws, seed)["allin_ev"], actions)
    middle = draws // 2
    first, second = gains[:middle].mean(axis=0), gains[middle:].mean(axis=0)
    heads = [heads_of(spot, a) if a in options else () for a in actions]
    return {
        "heads": [list(h) for h in heads],
        "on_menu": [a in options for a in actions],
        "gains": gains.mean(axis=0).tolist(),
        "oracle": float(np.mean([second[np.argmax(first)], first[np.argmax(second)]])),
        "choices": {
            name: {actions.index(a): p for a, p in dist.items()} for name, dist in choices.items()
        },
        "labels": [action_label(spot, a) if a in options else "pot_odds_raise" for a in actions],
    }


def evaluate(job: Job, label=label_training, source=pot_odds):
    """Source and label one opponent's decisions.

    ``label`` sets the training rows' targets, and ``source(seed)`` the hero who reaches them.
    """
    truth = ParametricBotModel(job.params, equity_samples=EQUITY_SAMPLES)
    rng = np.random.default_rng(job.seed)
    rows = []
    began = time.perf_counter()
    with threadpool_limits(limits=1):
        for seed in derive_seeds(job.seed, job.decisions):
            spot = source_spot(truth, rng, source)
            start = time.perf_counter()
            x = features(spot, EquityCache(flop_sample=LBR.flop_sample))
            row = {
                "x": x,
                "feature_seconds": time.perf_counter() - start,
                "street": spot.public.street.value,
                "facing_bet": spot.legal.can_fold,
                "effective_bb": min(spot.public.stacks) / TABLE.big_blind,
            }
            if job.role == "test":
                # Every spot has the same hand id, so a kept engine would reuse a stale range.
                row.update(label_test(spot, truth, practice_engine(), job.draws, seed))
                row["target"], row["mask"] = head_targets(
                    [tuple(h) for h, m in zip(row["heads"], row["on_menu"], strict=True) if m],
                    [g for g, m in zip(row["gains"], row["on_menu"], strict=True) if m],
                )
            else:
                row.update(label(spot, truth, job.draws, seed))
            rows.append(row)
    seconds = time.perf_counter() - began
    return {"role": job.role, "name": job.label, "rows": rows, "seconds": seconds}


def network_choice(row, prediction):
    """Index of the menu action the network values most; check or call scores zero."""
    best, choice = -np.inf, None
    for i, (names, on_menu) in enumerate(zip(row["heads"], row["on_menu"], strict=True)):
        if not on_menu:
            continue
        value = np.mean([prediction[HEADS.index(n)] for n in names]) if names else 0.0
        if value > best:
            best, choice = value, i
    return choice


def scored(row, dist):
    return float(sum(p * row["gains"][i] for i, p in dist.items()))


def train_network(train_rows, val_rows, seed, *, width=64, epochs=400, patience=30, scale=10.0):
    """Masked least squares on the labeled heads, stopped early on validation loss.

    Returns the network, the input mean and spread it normalizes by, and the fit's summary.
    The network predicts gains divided by ``scale``.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(1)

    def tensors(rows):
        x = torch.tensor(np.stack([r["x"] for r in rows]))
        y = torch.tensor(np.stack([r["target"] for r in rows])) / scale
        m = torch.tensor(np.stack([r["mask"] for r in rows]), dtype=torch.float32)
        return x, y, m

    x, y, m = tensors(train_rows)
    vx, vy, vm = tensors(val_rows)
    mean, std = x.mean(dim=0), x.std(dim=0) + 1e-6
    model = nn.Sequential(
        nn.Linear(x.shape[1], width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, len(HEADS)),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)

    def loss(xb, yb, mb):
        return (((model((xb - mean) / std) - yb) ** 2) * mb).sum() / mb.sum()

    best, best_state, waited, used = np.inf, None, 0, 0
    for epoch in range(epochs):
        model.train()
        for batch in torch.randperm(len(x), generator=generator).split(128):
            optimizer.zero_grad()
            loss(x[batch], y[batch], m[batch]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            current = float(loss(vx, vy, vm))
        if current < best:
            best, waited, used = current, 0, epoch + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, mean, std, {"epochs": used, "validation_mse_bb2": best * scale**2}


def fit(train_rows, val_rows, seed, *, scale=10.0, **options):
    """A trained network as a function from rows to predicted gains in bb."""
    import torch

    model, mean, std, info = train_network(train_rows, val_rows, seed, scale=scale, **options)

    def predict_rows(rows):
        with torch.no_grad():
            xb = torch.tensor(np.stack([r["x"] for r in rows]))
            return (model((xb - mean) / std) * scale).numpy()

    return predict_rows, info


def ensemble(train_rows, val_rows, seed, size=ENSEMBLE):
    """Average the predictions of networks that differ only in initialization and order."""
    members = [fit(train_rows, val_rows, s) for s in derive_seeds([seed, 77], size)]

    def predict_rows(rows):
        return np.mean([member(rows) for member, _ in members], axis=0)

    return predict_rows, [info for _, info in members]


def label_r2(rows, predictions):
    """Share of the test labels' variance the network explains, pooled over labeled heads."""
    target = np.concatenate([r["target"][r["mask"]] for r in rows])
    fitted = np.concatenate([p[r["mask"]] for r, p in zip(rows, predictions, strict=True)])
    return float(1 - np.sum((target - fitted) ** 2) / np.sum((target - target.mean()) ** 2))


def assess(tests, predict_rows):
    """Held-out gains of every chooser per test opponent, and their paired gaps."""
    per_opponent = {name: [] for name in CHOOSERS}
    streets = {s.value: {name: [] for name in CHOOSERS} for s in STREETS}
    fits = []
    for target in tests:
        rows = target["rows"]
        predictions = predict_rows(rows)
        fits.append(label_r2(rows, predictions))
        gains = {name: [] for name in CHOOSERS}
        for row, prediction in zip(rows, predictions, strict=True):
            row_gain = {
                "network": row["gains"][network_choice(row, prediction)],
                "oracle": row["oracle"],
                **{k: scored(row, d) for k, d in row["choices"].items()},
            }
            for name in CHOOSERS:
                gains[name].append(row_gain[name])
                streets[row["street"]][name].append(row_gain[name])
        for name in CHOOSERS:
            per_opponent[name].append(float(np.mean(gains[name])))
    return {
        "gain": {name: interval(v) for name, v in per_opponent.items()},
        "gaps": {
            f"{a}_minus_{b}": interval(np.subtract(per_opponent[a], per_opponent[b]))
            for a, b in GAPS
        },
        "by_street_pooled": {
            street: {name: float(np.mean(v)) if v else None for name, v in cell.items()}
            for street, cell in streets.items()
        },
        "label_r2": interval(fits),
    }


def jobs_for(seed, quick):
    plan = (
        {"train": (2, 10), "val": (1, 10), "test": (1, 4)}
        if quick
        else {
            "train": (8, 60),
            "val": (2, 60),
            "test": (5, 24),
        }
    )
    draws = {"train": 8, "val": 8, "test": 16} if quick else {"train": 32, "val": 32, "test": 64}
    pop_seed, job_seed = derive_seeds([seed, 9813], 2)
    rng = np.random.default_rng(pop_seed)
    jobs = []
    for role, (per_archetype, decisions) in plan.items():
        archetypes = tuple(ARCHETYPES) * per_archetype
        seeds = derive_seeds([job_seed, len(jobs)], len(archetypes))
        jobs += [
            Job(role, str(a), sample_params(a, rng), s, decisions, draws[role])
            for a, s in zip(archetypes, seeds, strict=True)
        ]
    return jobs, plan, draws


def generate(seed, workers, quick):
    jobs, plan, draws = jobs_for(seed, quick)
    key = hashlib.sha1(json.dumps([plan, draws], sort_keys=True).encode()).hexdigest()[:8]
    path = CACHE / f"seed{seed}_{key}.pkl"
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f), plan, draws, path
    start = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(evaluate, jobs):
            results.append(result)
            print(f"Labeled opponent {len(results)}/{len(jobs)} ({result['role']})", flush=True)
    data = {"targets": results, "seconds": time.perf_counter() - start}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(data, f)
    return data, plan, draws, path


def run(seed, workers, quick):
    data, plan, draws, path = generate(seed, workers, quick)
    by_role = {role: [t for t in data["targets"] if t["role"] == role] for role in plan}
    train = [r for t in by_role["train"] for r in t["rows"]]
    val = [r for t in by_role["val"] for r in t["rows"]]
    half = [r for t in by_role["train"][::2] for r in t["rows"]]
    tests = [r for t in by_role["test"] for r in t["rows"]]
    fits, results, predictors = {}, {}, {}
    for name, rows in (("full", train), ("half_opponents", half)):
        predictors[name], fits[name] = ensemble(rows, val, seed)
        results[name] = assess(by_role["test"], predictors[name])
    network_ms = []
    for row in tests:
        start = time.perf_counter()
        predictors["full"]([row])
        network_ms.append(1000 * (time.perf_counter() - start))
    config = {"workers": workers, "quick": quick, "plan": plan, "draws": draws}
    checks, advance = (None, None) if quick else decide(results)
    return {
        "metadata": run_metadata(seed, config),
        "generation_seconds": data["seconds"],
        "cache": path.relative_to(REPO_ROOT).as_posix(),
        "fits": fits,
        "results": results,
        "predictions": checks,
        "advance": advance,
        "computed_fallback_share": float(
            np.mean([r["choices"]["computed"] == r["choices"]["pot_odds"] for r in tests])
        ),
        "feature_ms_p95": float(np.percentile([1000 * r["feature_seconds"] for r in tests], 95)),
        "network_ms_p95": float(np.percentile(network_ms, 95)),
        "test_decisions": len(tests),
    }


def decide(results):
    """Registered predictions and whether the network advances to full-match qualification."""
    full, half = results["full"], results["half_opponents"]
    gaps = full["gaps"]
    checks = {
        "P1": gaps["network_minus_computed"]["estimate"] > 0,
        "P2": gaps["known_minus_network"]["estimate"] > 0,
        "P3": abs(full["gain"]["network"]["estimate"] - half["gain"]["network"]["estimate"]) < 0.25,
        "P4": full["label_r2"]["estimate"] < 0.6,
    }
    advance = (
        gaps["network_minus_computed"]["lower"] > 0 and gaps["network_minus_pot_odds"]["lower"] > 0
    )
    return checks, advance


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
    path = args.out or RESULTS_ROOT / "phase3" / "holdem_betting_model" / "report.json"
    if args.seed == 2026 and path.exists():
        parser.error("the registered result already exists")
    print(f"Saved {save_json(run(args.seed, args.workers, args.quick), path)}", flush=True)


if __name__ == "__main__":
    main()
