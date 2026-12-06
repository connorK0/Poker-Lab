"""Restricted heads-up preflop study, planned before seed 2026.

The exact game compares a small blind allowed to min-raise with an embedded push/fold
Nash strategy. Against the new opening size, the baseline re-shoves with its original
call probabilities. This assumption is specific to the restricted comparison. In full
hold'em both opponents use the same pot-odds fallback whenever their respective
preflop games do not cover a decision.

The full hold'em comparison uses the same duplicate deals and LBR action menu for both
opponents at each stack. The menu includes the half-pot raise, which opens to 2 bb
from the small blind. Local best response is a lower bound against each opponent.
A difference between two such bounds does not order their true exploitabilities.

Run once with seed 2026 from the clean registration commit. Use stacks 10, 15,
20, 25 and 30 bb, 2,000 CFR+ iterations with the default averaging, and 2,000
duplicate deals per stack and opponent. Sample 300 flop runouts for local best
response and use the existing exact turn and river equity calculations. For each
opponent, average the responder's all-in-adjusted payoffs over the two seats of
each duplicate deal. Report both lower-bound estimates and a paired 95% t interval
for their difference at each depth, in mbb per hand.

Predictions selected on development seeds 98 and 99:

P1. The LP exploitability has magnitude below 1e-7 bb at all five depths.
Disabling the min-raise at 20 bb reproduces the push/fold LP value and action
probabilities exactly.
P2. The small blind's best-response gain against the embedded push/fold
baseline is positive at 10 bb and increases strictly at every higher depth.
P3. At each depth the average CFR+ strategy's exploitability is below 0.001 bb
and its value differs from the LP value by less than 0.001 bb.
P4. The paired responder payoff (min-raise opponent minus push/fold opponent)
is negative at all five depths. At the shallowest and deepest depths its
individual 95% intervals also have upper limits below zero.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from experiments.common import REPO_ROOT, run_metadata, save_json
from experiments.phase2_lbr import FCPA
from poker_lab.evaluation.intervals import t_interval
from poker_lab.exploit.lbr.agent import LBRConfig, LocalBestResponse
from poker_lab.exploit.lbr.equity import combo_class_index
from poker_lab.exploit.lbr.match import lbr_match
from poker_lab.exploit.lbr.models import PotOddsModel, PushFoldModel, RangeModel, Situation, Table
from poker_lab.games.evaluate import expected_value, exploitability, exploitability_report
from poker_lab.games.min_raise import (
    MAX_STACK,
    MinRaiseGame,
    closed_form_best_responses,
    min_raise_equilibrium,
    push_fold_in_larger_game,
)
from poker_lab.games.push_fold import SB, push_fold_tree
from poker_lab.games.tree import compile_tree
from poker_lab.solvers.cfr import CFRSolver
from poker_lab.solvers.lp import solve_lp
from poker_lab.strategy import PotOddsStrategy, PushFoldStrategy, StrategyAgent, nash_ranges
from poker_lab.strategy.min_raise import MinRaiseStrategy, min_raise_menu, min_raise_spot
from poker_lab.strategy.push_fold import OffTree

STACKS = (10, 15, 20, 25, 30)
# A half-pot raise from the unopened small blind is exactly the 2 bb min-raise.
LBR_ACTIONS = (*FCPA, "half")


class MinRaiseRangeModel(RangeModel):
    name = "min_raise_nash"

    def __init__(self, strategy: MinRaiseStrategy):
        self.strategy = strategy
        self.fallback = PotOddsModel()
        self._probabilities: dict[tuple[float, str], dict[str, np.ndarray]] = {}

    def probabilities(self, stack: float, history: str) -> dict[str, np.ndarray]:
        key = (stack, history)
        if key not in self._probabilities:
            self._probabilities[key] = {
                label: row[combo_class_index()]
                for label, row in self.strategy.class_probabilities(stack, history).items()
            }
        return self._probabilities[key]

    def table(self, s: Situation) -> Table:
        try:
            stack, history = min_raise_spot(s.public, s.seat)
            menu = min_raise_menu(history, s.legal)
        except OffTree:
            return self.fallback.table(s)
        return [
            (menu[label], np.where(s.live, p, 0.0))
            for label, p in self.probabilities(stack, history).items()
        ]


def exact_row(stack: float, cfr_iterations: int) -> dict:
    solution = min_raise_equilibrium(stack)
    tree = solution.policy.tree
    baseline = push_fold_in_larger_game(tree, *nash_ranges(stack))
    baseline_report = exploitability_report(baseline)
    equilibrium = exploitability_report(solution.policy)
    if not abs(equilibrium.exploitability) < 1e-7:
        raise RuntimeError(f"{stack:g} bb LP exploitability: {equilibrium.exploitability:.3g}")
    for policy, report in ((solution.policy, equilibrium), (baseline, baseline_report)):
        np.testing.assert_allclose(
            closed_form_best_responses(stack, policy), report.br_values, rtol=0, atol=1e-9
        )
    cfr = CFRSolver(tree)
    cfr.iterate(cfr_iterations)
    approximate = cfr.average_policy()
    return {
        "stack": stack,
        "lp_value_bb": solution.value,
        "lp_exploitability_bb": equilibrium.exploitability,
        "push_fold_exploitability_bb": baseline_report.exploitability,
        "min_raise_gain_bb": baseline_report.gains[SB],
        "cfr_value_bb": expected_value(approximate),
        "cfr_exploitability_bb": exploitability(approximate),
    }


def full_holdem_row(stack: float, seed: int, deals: int, flop_sample: int) -> dict:
    def make_push_fold():
        return PushFoldStrategy(fallback=PotOddsStrategy(seed=1), max_stack=MAX_STACK)

    def make_min_raise():
        return MinRaiseStrategy(fallback=PotOddsStrategy(seed=1))

    config = LBRConfig(actions=LBR_ACTIONS, flop_sample=flop_sample)
    deal_seed = int(np.random.SeedSequence([seed, int(stack)]).generate_state(1)[0])
    per_deal = {}
    for name, make_strategy, model in (
        ("push_fold", make_push_fold, PushFoldModel(make_push_fold(), fallback=PotOddsModel())),
        ("min_raise", make_min_raise, MinRaiseRangeModel(make_min_raise())),
    ):

        def make_opponent(factory=make_strategy):
            return StrategyAgent(factory())

        result = lbr_match(
            make_opponent,
            partial(LocalBestResponse, model, config),
            n_deals=deals,
            seed=deal_seed,
            stack_bb=stack,
        )
        per_deal[name] = 1000 * result.per_deal / result.big_blind
    difference = per_deal["min_raise"] - per_deal["push_fold"]
    return {
        "stack": stack,
        **{name: t_interval(values).as_dict() for name, values in per_deal.items()},
        "difference": t_interval(difference).as_dict(),
    }


def verify_disabled_branch() -> bool:
    stack = 20
    actual = solve_lp(compile_tree(MinRaiseGame(stack, allow_min_raise=False)))
    expected = solve_lp(push_fold_tree(stack))
    return actual.value == expected.value and np.array_equal(
        actual.policy.probs, expected.policy.probs
    )


def _source_hash() -> str:
    """Identify the actual source and matchup inputs in development and registered runs."""
    paths = subprocess.check_output(
        [
            "git",
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            "experiments",
            "poker_lab",
            "pyproject.toml",
        ],
        cwd=REPO_ROOT,
    )
    digest = hashlib.sha256()
    for source in sorted(set(paths.decode("utf-8").split("\0"))):
        path = Path(source)
        inputs = {".py", ".json", ".npz", ".toml", ".yaml", ".yml"}
        if path.suffix in inputs and path.parts[:2] != ("experiments", "results"):
            digest.update(source.encode("utf-8") + b"\0")
            working_file = REPO_ROOT / path
            if working_file.is_file():
                # Hash content separately to preserve the file boundaries in the manifest.
                digest.update(hashlib.sha256(working_file.read_bytes()).digest())
            else:
                digest.update(b"missing")
    return digest.hexdigest()


def _write_checkpoint(report: dict[str, Any], checkpoint: Path) -> None:
    temporary = checkpoint.with_name(f"{checkpoint.name}.{uuid4().hex}.tmp")
    try:
        save_json(report, temporary)
        temporary.replace(checkpoint)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_progress(
    report: dict[str, Any], metadata: dict[str, Any], stacks: tuple[int, ...]
) -> None:
    stable = ("seed", "config", "git", "python", "platform", "packages", "source_sha256")
    for key in stable:
        if report["metadata"][key] != metadata[key]:
            raise ValueError(f"the checkpoint has a different {key}")
    exact = tuple(row["stack"] for row in report["exact"])
    played = tuple(row["stack"] for row in report["full_holdem"])
    if (
        exact != stacks[: len(exact)]
        or played != exact[: len(played)]
        or len(exact) - len(played) not in (0, 1)
        or not report["matches_push_fold_with_min_raise_disabled"]
    ):
        raise ValueError("the checkpoint does not contain a valid prefix of the study")


def run(
    seed: int,
    out: Path,
    *,
    stacks: tuple[int, ...] = STACKS,
    cfr_iterations: int = 2000,
    deals: int = 2000,
    flop_sample: int = 300,
    resume: bool = False,
) -> Path:
    """Persist completed calculations and resume unfinished depths with the same inputs."""
    config = {
        "stacks": list(stacks),
        "deals": deals,
        "cfr_iterations": cfr_iterations,
        "flop_sample": flop_sample,
        "lbr_actions": list(LBR_ACTIONS),
    }
    checkpoint, final = out / ".min_raise_progress.json", out / "min_raise.json"
    if final.exists():
        raise ValueError(f"a completed result already exists at {final}")
    if checkpoint.exists() != resume:
        raise ValueError("use --resume for an existing checkpoint or a fresh output directory")
    metadata = run_metadata(seed, config)
    if seed == 2026:
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=REPO_ROOT
        )
        if status or metadata["git"]["dirty"] is not False:
            raise ValueError("seed 2026 requires a clean checkout of the registered study")
    metadata["source_sha256"] = _source_hash()
    if resume:
        report = json.loads(checkpoint.read_text(encoding="utf-8"))
        _validate_progress(report, metadata, stacks)
    else:
        if not verify_disabled_branch():
            raise RuntimeError("turning off the min-raise did not reproduce push/fold")
        report = {
            "metadata": metadata,
            "matches_push_fold_with_min_raise_disabled": True,
            "exact": [],
            "full_holdem": [],
        }
        _write_checkpoint(report, checkpoint)
    for i in range(len(report["full_holdem"]), len(stacks)):
        stack = stacks[i]
        if i == len(report["exact"]):
            print(f"{stack} bb: LP and CFR+", flush=True)
            report["exact"].append(exact_row(stack, cfr_iterations))
            _write_checkpoint(report, checkpoint)
        print(f"{stack} bb: duplicate full hold'em", flush=True)
        report["full_holdem"].append(full_holdem_row(stack, seed, deals, flop_sample))
        _write_checkpoint(report, checkpoint)
    checkpoint.replace(final)
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stacks", type=int, nargs="+", choices=STACKS, default=STACKS)
    parser.add_argument("--cfr-iterations", type=int, default=2000)
    parser.add_argument("--deals", type=int, default=2000)
    parser.add_argument("--flop-sample", type=int, default=300)
    parser.add_argument("--resume", action="store_true", help="continue the same run")
    args = parser.parse_args()
    if args.cfr_iterations < 1 or args.deals < 2 or args.flop_sample < 1:
        parser.error("positive iterations and flop sample, and at least two deals are required")
    try:
        run(
            args.seed,
            args.out,
            stacks=tuple(args.stacks),
            cfr_iterations=args.cfr_iterations,
            deals=args.deals,
            flop_sample=args.flop_sample,
            resume=args.resume,
        )
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
