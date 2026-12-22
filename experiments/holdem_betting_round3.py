"""Round 3 of the betting network: labels from play against the computed opponent (development).

The full-match qualification's development runs (seeds 98 and 99) found the Step 65 risk network
strong against bots, stationary or adapting (match wins minus the computed opponent's: about
+0.14 and +0.16), and ahead of pot odds head to head (first-player share about 0.64), but losing
head to head to the computed opponent: it won about 14% of duels on both seeds (0.136 [0.114,
0.159] and 0.144 [0.120, 0.167]). A local diagnosis (post hoc, 60 duels with the seed-98
network) found the cause: the computed opponent re-raises almost every preflop raise, and the
network, which only ever trained against parametric bots that rarely do, folds to the re-raise;
73% of hands ended with the network folding preflop.

Round 3 keeps round 2's method (policy iteration with the risk label: each result x scores
x - 0.004 x^2, the network finishing the hand) and adds decisions met in duels. A duel decision
comes from a hand the network or pot odds plays against a duel opponent at a random stack split;
the label replays each menu action with that opponent continuing. Its hidden cards are the ones it
was really dealt: one draw from the right posterior, since the hand was played by the policy being
labeled against and the decision to keep was drawn before the deal. Boards still to come are drawn
afresh per replay. Training uses round 2's bot rows plus the duel rows, and an iteration keeps the
earlier iterations' duel rows.

Development so far (seed 98, small plan: 1,200 duel decisions per iteration, 8 draws; all post
hoc). Duels against the computed player alone fixed the duel and broke the rest: after two
iterations the network won 0.77 of duels against it but fell to 0.79 match wins against bots
(level with the computed player) and lost duels to pot odds (0.41): the inputs cannot tell the
opponents apart, so it learned to re-raise everyone. Duels against an equal mix of the computed
player, pot odds and the finishing network itself (a step of fictitious self-play) held up:
after two iterations, match wins minus the computed player's +0.087 [+0.030, +0.145] (stationary)
and +0.087 [+0.000, +0.175] (adapting), duel shares 0.77 against the computed player and 0.65
against pot odds (small qualification plan). The full plan keeps that ratio of duel to bot rows.

A first full development run (commit 1abea98) passed the qualification's four questions on both
seeds, but it chose each decision after its hand was over, which tilts the opponent's cards (its
mean equity against a random hand moved by +0.012, +0.003 and -0.004 for the three opponents).
The review before registration found this; it is fixed here and development was rerun.

Development only, seeds 98 and 99. Run with
``python -m experiments.holdem_betting_round3 --seed 98 --network <risk.npz> --rows <rows.npz>
--out <json>``: ``--network`` is the seed's round-2 risk network (the policy finishing hands),
``--rows`` the round-2 bot rows of the same seed; add ``--opponents computed pot_odds self``
for the mix, and ``--iteration 2 --earlier <duel_rows.npz>`` (with the first iteration's network
as ``--network``) for the second iteration.
"""

from __future__ import annotations

import argparse
import functools
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.common import derive_seeds, positive_int, run_metadata, save_json
from experiments.holdem_betting_model import (
    MIN_BB,
    TOTAL_BB,
    features,
    head_targets,
    heads_of,
    menu,
    paired_gains,
    practice_engine,
)
from experiments.holdem_betting_round2 import RISK, WIDTH, NetworkAgent, source_player
from experiments.holdem_betting_scaled import train_ensemble
from experiments.holdem_label_stability import KINDS
from experiments.holdem_value_audit import (
    HERO,
    LBR,
    TABLE,
    VILLAIN,
    Replay,
    pot_odds,
    sampled_deck,
    table,
)
from poker_lab.engine.agent import Agent, DecisionKind
from poker_lab.exploit.lbr.equity import EquityCache, cards_to_ids, combo_index
from poker_lab.exploit.lbr.match import lbr_result

SALT = 3127
OPPONENTS = ("computed", "pot_odds", "self")
MAX_DECISIONS = 8  # raise decisions considered per hand (at most 7 seen in 5,534 hands)


def build_villain(name, arrays, seed):
    """A fresh duel opponent: the computed player, pot odds, or the finishing network itself."""
    if name == "computed":
        return practice_engine()  # fresh: it tracks ranges by hand id
    if name == "pot_odds":
        return pot_odds(seed)
    return NetworkAgent(arrays, seed)


PLANS = {  # duel decisions (train, val), draws per decision
    "full": {"train": 1500, "val": 250, "draws": 16, "chunk": 25},
    "small": {"train": 1200, "val": 200, "draws": 8, "chunk": 25},
    "quick": {"train": 8, "val": 4, "draws": 2, "chunk": 4},
}


class CaptureNth(Agent):
    """Keep the hand's decision number ``index`` (from 0) with a legal raise; play ``policy``."""

    def __init__(self, policy, index):
        self.policy, self.index, self.met, self.spot = policy, index, 0, None

    def act(self, view, rng):
        if view.legal.can_bet_or_raise:
            if self.met == self.index:
                self.spot = view
            self.met += 1
        return self.policy.act(view, rng)


def duel_spot(arrays, rng, opponent="computed"):
    """One raise decision met against ``opponent``, and the opponent's real hole cards.

    Which decision to keep is drawn before the deal, and hands that never reach it are skipped,
    so every decision met is equally likely. Choosing among a finished hand's decisions instead
    would favor hands that ended early, which tilts the opponent's cards by its later play.
    """
    while True:
        index = int(rng.integers(MAX_DECISIONS))
        hero = CaptureNth(source_player(arrays, int(rng.integers(2**32))), index)
        hero_bb = int(rng.integers(MIN_BB, TOTAL_BB - MIN_BB + 1))
        bb = TABLE.big_blind
        stacks = {HERO: hero_bb * bb, VILLAIN: (TOTAL_BB - hero_bb) * bb}
        seed, button = int(rng.integers(2**32)), int(rng.integers(2))
        hand = table(
            hero,
            build_villain(opponent, arrays, seed + 1),
            seed,
            button=button,
            starting_stacks=stacks,
        ).play_hand()
        if hero.spot is not None:
            cards = [o.card for o in hand.hole_cards_of(VILLAIN).cards]
            return hero.spot, combo_index(*cards_to_ids(cards))


def replay_vs(spot, action, deck, seed, arrays, opponent="computed"):
    prefix = [a for a in spot.public.actions if a.action_type.is_decision]
    actor = Replay(
        tuple(a for a in prefix if a.seat == HERO),
        NetworkAgent(arrays, seed),
        pivot=spot,
        forced=action,
    )
    villain = Replay(
        tuple(a for a in prefix if a.seat == VILLAIN),
        build_villain(opponent, arrays, seed + 1),
        respond=action.kind is DecisionKind.BET_RAISE,
    )
    starting = {seat.seat: seat.starting_stack for seat in spot.public.seats}
    hand = table(actor, villain, seed, button=spot.public.button_seat, starting_stacks=starting)
    played = hand.play_hand(deck)
    if not actor.used_pivot:
        raise ValueError("replay ended before the selected decision")
    return played


def label_duel(spot, combo, arrays, draws, seed, opponent="computed"):
    actions = menu(spot, None)
    deck_rng = random.Random(seed)
    results = {kind: np.empty((draws, len(actions))) for kind in KINDS}
    for i, branch in enumerate(derive_seeds(seed, draws)):
        deck = sampled_deck(spot, combo, deck_rng)
        for j, action in enumerate(actions):
            hand = replay_vs(spot, action, deck, branch, arrays, opponent)
            for kind, value in zip(KINDS, lbr_result(hand, HERO, salt=branch), strict=True):
                results[kind][i, j] = value / TABLE.big_blind
    heads = [heads_of(spot, a) for a in actions]
    target, mask = head_targets(heads, paired_gains(results["allin_ev"], actions).mean(axis=0))
    utility = results["allin_ev"] - RISK * results["raw"] ** 2
    risk_target, _ = head_targets(heads, paired_gains(utility, actions).mean(axis=0))
    return {"target": target, "risk_target": risk_target, "mask": mask}


def label_chunk(job, arrays, draws):
    role, opponent, seeds = job
    rows = []
    with threadpool_limits(limits=1):
        for seed in seeds:
            rng = np.random.default_rng(seed)
            spot, combo = duel_spot(arrays, rng, opponent)
            row = {
                "x": features(spot, EquityCache(flop_sample=LBR.flop_sample)),
                "street": spot.public.street.value,
                "facing_bet": spot.legal.can_fold,
            }
            row.update(label_duel(spot, combo, arrays, draws, int(rng.integers(2**32)), opponent))
            row["opponent"] = opponent
            rows.append(row)
    return role, rows


def load_duel_rows(paths):
    """Earlier iterations' duel rows, as training rows with the risk target."""
    out = {"train": [], "val": []}
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            for role in out:
                out[role] += [
                    {"x": x, "target": t, "mask": m}
                    for x, t, m in zip(
                        z[f"{role}_x"], z[f"{role}_risk_target"], z[f"{role}_mask"], strict=True
                    )
                ]
    return out


def load_rows(path):
    """Round 2's bot rows, as training rows with the risk target."""
    with np.load(path, allow_pickle=False) as z:
        return {
            role: [
                {"x": x, "target": t, "mask": m}
                for x, t, m in zip(
                    z[f"{role}_x"], z[f"{role}_risk_target"], z[f"{role}_mask"], strict=True
                )
            ]
            for role in ("train", "val")
        }


def run(
    seed,
    network_path,
    rows_path,
    workers,
    mode,
    out,
    earlier=(),
    iteration=1,
    opponents=("computed",),
):
    plan = PLANS[mode]
    with np.load(network_path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    start = time.perf_counter()
    jobs = []
    for i, role in enumerate(("train", "val")):
        for name in opponents:
            n = plan[role] // len(opponents)
            seeds = derive_seeds([seed, SALT, iteration, i, OPPONENTS.index(name)], n)
            step = plan["chunk"]
            jobs += [(role, name, seeds[k : k + step]) for k in range(0, n, step)]
    duel = {"train": [], "val": []}
    work = functools.partial(label_chunk, arrays=arrays, draws=plan["draws"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (role, rows) in enumerate(pool.map(work, jobs), 1):
            duel[role] += rows
            print(f"Labeled chunk {i}/{len(jobs)}", flush=True)
    labeled = time.perf_counter()
    bots, kept = load_rows(rows_path), load_duel_rows(earlier)
    data = {
        role: bots[role] + kept[role] + [{**r, "target": r["risk_target"]} for r in duel[role]]
        for role in ("train", "val")
    }
    network, fit = train_ensemble(data["train"], data["val"], seed, WIDTH)
    np.savez_compressed(out.parent / "round3.npz", **network)
    np.savez_compressed(
        out.parent / "duel_rows.npz",
        **{
            f"{role}_{k}": np.stack([r[k] for r in rs])
            for role, rs in duel.items()
            for k in ("x", "target", "risk_target", "mask")
        },
    )
    return {
        "metadata": run_metadata(seed, {"workers": workers, "mode": mode, "plan": plan}),
        "label_seconds": labeled - start,
        "train_seconds": time.perf_counter() - labeled,
        "iteration": iteration,
        "opponents": list(opponents),
        "rows": {
            role: {"bots": len(bots[role]), "earlier": len(kept[role]), "duel": len(duel[role])}
            for role in duel
        },
        "fit": fit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=(98, 99))
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--earlier", type=Path, nargs="*", default=[])
    parser.add_argument("--iteration", type=positive_int, default=1)
    parser.add_argument("--opponents", nargs="+", choices=OPPONENTS, default=["computed"])
    parser.add_argument("--workers", type=positive_int, default=4)
    parser.add_argument("--mode", choices=tuple(PLANS), default="full")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = args.mode
    report = run(
        args.seed,
        args.network,
        args.rows,
        args.workers,
        mode,
        args.out,
        args.earlier,
        args.iteration,
        tuple(args.opponents),
    )
    print(f"Saved {save_json(report, args.out)}", flush=True)


if __name__ == "__main__":
    main()
