"""Scale up the betting network's training opponents (Section 3, step 2).

The Step 63 pilot advanced, but with half its 40 training opponents its edge over the
computed opponent fell to +0.28 bb [-0.02, +0.58] on the registered seed. This study
labels eight times as many training opponents with the pilot's generator unchanged: the
same capture rule, natural-play labels, features, network family and choosers. Only the
amount of data and the network width change.

Each seed labels 320 training opponents (64 per archetype) with 60 decisions each, 20
validation opponents with 60 decisions and 80 test opponents (16 per archetype) with 24
decisions scored on 64 new draws. Each role draws its opponents from its own stream, and
training opponents cycle through the archetypes, so the first 40, 80 or 160 training
opponents, and the first 30 decisions of each, are exactly what a smaller run would have
labeled. One labeled set therefore gives the learning curve: five-network ensembles on 40,
80, 160 and 320 opponents, all scored on the same test decisions. Diagnostics on all 320
opponents: half the decisions per opponent (as many rows as 160 opponents, twice the
variety), labels averaged over the first 16 of the 32 draws, and hidden layers of 128 and
256 instead of 64. Networks are compared by paired differences in held-out gain per
decision, averaged within test opponents, with 95% t intervals across test opponents.

Development on seeds 98 and 99 used 40 test opponents (bb per decision, seed 98 first).
At width 64, 320 training opponents beat 40 by +0.18 [+0.01, +0.35] and +0.18 [+0.04,
+0.32]. The first doubling (40 to 80) added +0.16 and +0.10, the last (160 to 320) -0.06
and +0.06. On 320 opponents, the 32-draw labels beat the 16-draw ones by -0.05 and +0.06,
width 128 beat width 64 by +0.07 and +0.08, and width 256 by +0.02 and +0.08. Half the
decisions on twice the opponents (the same number of rows) changed the gain by -0.06 and
-0.05. Width 128 on 320 opponents beat the computed opponent by +0.73 [+0.44, +1.02] and
+0.77 [+0.43, +1.11], and the 40-opponent, width-64 network by +0.26 on both seeds (from
the reported gains). Labeling took 3.4 and 3.5 hours on four Kaggle cores; fitting all
eight ensembles took 8 and 9 minutes.

Chosen after development: the primary network is width 128 on all 320 opponents, and the
test set doubles to 80 opponents to narrow the intervals. The primary network's weights
are saved beside the report, with a NumPy forward pass that needs no PyTorch.

Registered predictions for seed 2026:
S1. The primary network gains more than the pilot-size network (40 opponents, width 64),
    with the lower 95% bound of the paired difference above zero.
S2. At width 64, 320 training opponents beat 40, with a lower bound above zero.
S3. Returns diminish: 160 to 320 opponents adds less than 40 to 80 (point estimates).
S4. The 32-draw labels beat the 16-draw ones by less than 0.10 bb (point estimate).
S5. Width 128 beats width 64 on 320 opponents (point estimate).

Carry the primary network to full-match qualification (Section 3, step 3) only if its
paired gains over the computed opponent and over pot odds both have lower 95% bounds above
zero. Otherwise keep the computed opponent and revisit the labels and features. The
predictions describe what scaling bought; they do not gate the decision.

Run with ``python -m experiments.holdem_betting_scaled --seed 2026 --workers 4``.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.common import (
    REPO_ROOT,
    RESULTS_ROOT,
    derive_seeds,
    positive_int,
    run_metadata,
    save_json,
)
from experiments.holdem_betting_model import (
    ENSEMBLE,
    Job,
    assess,
    evaluate,
    head_targets,
    heads_of,
    menu,
    network_choice,
    paired_gains,
    train_network,
)
from experiments.holdem_label_stability import replay_values
from experiments.holdem_value_audit import interval
from poker_lab.bots import ARCHETYPES, sample_params

ROLES = ("train", "val", "test")
SALT = 9814
SCALE = 10.0
CACHE = REPO_ROOT / "experiments" / "cache" / "holdem_betting_scaled"
PLANS = {
    "full": {"train": (64, 60), "val": (4, 60), "test": (16, 24)},
    "quick": {"train": (8, 4), "val": (1, 4), "test": (1, 4)},
}
DRAWS = {
    "full": {"train": 32, "val": 32, "test": 64},
    "quick": {"train": 8, "val": 8, "test": 16},
}
# Each fit: share of the training opponents (per archetype), share of each opponent's
# decisions, which label average ("all" draws or the first "half"), and hidden width.
FITS = {
    "opponents_eighth": (1 / 8, 1, "all", 64),
    "opponents_quarter": (1 / 4, 1, "all", 64),
    "opponents_half": (1 / 2, 1, "all", 64),
    "opponents_all": (1, 1, "all", 64),
    "half_decisions": (1, 1 / 2, "all", 64),
    "half_draws": (1, 1, "half", 64),
    "width_128": (1, 1, "all", 128),
    "width_256": (1, 1, "all", 256),
}
PRIMARY = "width_128"
# Paired differences in the network's held-out gain: (minuend, subtrahend).
COMPARISONS = (
    (PRIMARY, "opponents_eighth"),
    ("opponents_all", "opponents_eighth"),
    ("opponents_quarter", "opponents_eighth"),
    ("opponents_half", "opponents_quarter"),
    ("opponents_all", "opponents_half"),
    ("half_decisions", "opponents_half"),
    ("opponents_all", "half_draws"),
    ("width_128", "opponents_all"),
    ("width_256", "opponents_all"),
)


def label_with_half(spot, truth, draws, seed):
    """Training targets averaged over all draws, and over the first half of them."""
    actions = menu(spot, truth)
    gains = paired_gains(replay_values(spot, truth, actions, draws, seed)["allin_ev"], actions)
    heads = [heads_of(spot, a) for a in actions]
    target, mask = head_targets(heads, gains.mean(axis=0))
    target_half, _ = head_targets(heads, gains[: draws // 2].mean(axis=0))
    return {"target": target, "mask": mask, "target_half": target_half}


def jobs_for(seed, plan, draws):
    """Opponents per role from separate streams, so smaller plans are prefixes of larger."""
    jobs = []
    for i, role in enumerate(ROLES):
        per_archetype, decisions = plan[role]
        pop_seed, job_seed = derive_seeds([seed, SALT, i], 2)
        rng = np.random.default_rng(pop_seed)
        archetypes = tuple(ARCHETYPES) * per_archetype
        seeds = derive_seeds(job_seed, len(archetypes))
        jobs += [
            Job(role, str(a), sample_params(a, rng), s, decisions, draws[role])
            for a, s in zip(archetypes, seeds, strict=True)
        ]
    return jobs


def generate(seed, workers, mode):
    plan, draws = PLANS[mode], DRAWS[mode]
    key = hashlib.sha1(json.dumps([plan, draws, SALT], sort_keys=True).encode()).hexdigest()[:8]
    path = CACHE / f"seed{seed}_{key}.pkl"
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f), path
    jobs = jobs_for(seed, plan, draws)
    start = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(functools.partial(evaluate, label=label_with_half), jobs):
            results.append(result)
            print(f"Labeled opponent {len(results)}/{len(jobs)} ({result['role']})", flush=True)
    data = {"targets": results, "seconds": time.perf_counter() - start}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(data, f)
    return data, path


def select_rows(targets, opponents, decisions, labels):
    """The first opponents and decisions, with targets from all draws or the first half."""
    rows = [r for t in targets[:opponents] for r in t["rows"][:decisions]]
    if labels == "all":
        return rows
    return [{**r, "target": r["target_half"]} for r in rows]


def pack(nets, scale=SCALE):
    """An ensemble as arrays: the shared input normalization and each member's layers."""
    from torch import nn

    _, mean, std, _ = nets[0]
    arrays = {"mean": mean.numpy(), "std": std.numpy(), "scale": np.float32(scale)}
    for i, (model, *_rest) in enumerate(nets):
        layers = [m for m in model if isinstance(m, nn.Linear)]
        for j, layer in enumerate(layers):
            arrays[f"net{i}_w{j}"] = layer.weight.detach().numpy().copy()
            arrays[f"net{i}_b{j}"] = layer.bias.detach().numpy().copy()
    return arrays


def forward(arrays, x):
    """Mean predicted gains in bb of the ensemble's members: NumPy only, as play would run it."""
    z = (np.asarray(x, dtype=np.float32) - arrays["mean"]) / arrays["std"]
    members = sum(k.endswith("_w0") for k in arrays)
    outputs = []
    for i in range(members):
        h, j = z, 0
        while f"net{i}_w{j}" in arrays:
            if j:
                h = np.maximum(h, 0)
            h = h @ arrays[f"net{i}_w{j}"].T + arrays[f"net{i}_b{j}"]
            j += 1
        outputs.append(h)
    return np.mean(outputs, axis=0) * arrays["scale"]


def predictor(arrays):
    return lambda rows: forward(arrays, np.stack([r["x"] for r in rows]))


def train_ensemble(train_rows, val_rows, seed, width):
    """Five networks that differ only in initialization and batch order (as in Step 63)."""
    nets = [
        train_network(train_rows, val_rows, s, width=width, scale=SCALE)
        for s in derive_seeds([seed, 77], ENSEMBLE)
    ]
    return pack(nets), [info for *_, info in nets]


def network_gains(tests, predict_rows):
    """The network's mean held-out gain per test opponent."""
    gains = []
    for target in tests:
        rows = target["rows"]
        chosen = [
            row["gains"][network_choice(row, p)]
            for row, p in zip(rows, predict_rows(rows), strict=True)
        ]
        gains.append(float(np.mean(chosen)))
    return gains


def run(seed, workers, mode):
    data, path = generate(seed, workers, mode)
    plan, draws = PLANS[mode], DRAWS[mode]
    by_role = {role: [t for t in data["targets"] if t["role"] == role] for role in ROLES}
    per_archetype, decisions = plan["train"]
    tests = [r for t in by_role["test"] for r in t["rows"]]
    fits, results, per_opponent, networks = {}, {}, {}, {}
    for name, (opp_share, dec_share, labels, width) in FITS.items():
        opponents = round(per_archetype * opp_share) * len(ARCHETYPES)
        used = round(decisions * dec_share)
        train = select_rows(by_role["train"], opponents, used, labels)
        val = select_rows(by_role["val"], len(by_role["val"]), plan["val"][1], labels)
        networks[name], members = train_ensemble(train, val, seed, width)
        fits[name] = {
            "opponents": opponents,
            "decisions": used,
            "labels": labels,
            "width": width,
            "rows": len(train),
            "members": members,
        }
        results[name] = assess(by_role["test"], predictor(networks[name]))
        per_opponent[name] = network_gains(by_role["test"], predictor(networks[name]))
        print(f"Fitted {name}: {len(train)} rows", flush=True)
    network_ms = []
    for row in tests:
        start = time.perf_counter()
        forward(networks[PRIMARY], row["x"][None, :])
        network_ms.append(1000 * (time.perf_counter() - start))
    config = {"workers": workers, "mode": mode, "plan": plan, "draws": draws, "fits": FITS}
    report = {
        "metadata": run_metadata(seed, config),
        "generation_seconds": data["seconds"],
        "worker_seconds": {role: float(sum(t["seconds"] for t in by_role[role])) for role in ROLES},
        "cache": path.relative_to(REPO_ROOT).as_posix(),
        "primary": PRIMARY,
        "fits": fits,
        "results": results,
        "comparisons": {
            f"{a}_minus_{b}": interval(np.subtract(per_opponent[a], per_opponent[b]))
            for a, b in COMPARISONS
        },
        "computed_fallback_share": float(
            np.mean([r["choices"]["computed"] == r["choices"]["pot_odds"] for r in tests])
        ),
        "feature_ms_p95": float(np.percentile([1000 * r["feature_seconds"] for r in tests], 95)),
        "network_ms_p95": float(np.percentile(network_ms, 95)),
        "test_decisions": len(tests),
    }
    report["predictions"], report["advance"] = (None, None) if mode == "quick" else decide(report)
    return report, networks[PRIMARY]


def decide(report):
    """The registered predictions S1-S5 and the qualification rule."""
    compare = report["comparisons"]
    gaps = report["results"][report["primary"]]["gaps"]
    checks = {
        "S1": compare[f"{report['primary']}_minus_opponents_eighth"]["lower"] > 0,
        "S2": compare["opponents_all_minus_opponents_eighth"]["lower"] > 0,
        "S3": compare["opponents_all_minus_opponents_half"]["estimate"]
        < compare["opponents_quarter_minus_opponents_eighth"]["estimate"],
        "S4": compare["opponents_all_minus_half_draws"]["estimate"] < 0.10,
        "S5": compare["width_128_minus_opponents_all"]["estimate"] > 0,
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
    path = args.out or RESULTS_ROOT / "phase3" / "holdem_betting_scaled" / "report.json"
    if args.seed == 2026 and path.exists():
        parser.error("the registered result already exists")
    report, arrays = run(args.seed, args.workers, "quick" if args.quick else "full")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.parent / "network.npz", **arrays)
    print(f"Saved {save_json(report, path)}", flush=True)


if __name__ == "__main__":
    main()
