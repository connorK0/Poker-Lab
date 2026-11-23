"""Scale neural next-action prediction in full no-limit hold'em on CUDA.

Use the same public inputs, targets and complete-hand firewall as Step 48. Compare
its boosted tree and compact MLP with a four-block residual MLP (width 192) and a
three-layer, four-head Transformer (width 96). The Transformer attends over the
six observable actions before the decision plus a token for the current situation
and opponent profile. Padding cannot participate as a key. The residual MLP also
fits on half of the training leagues to measure the effect of data scale.

The heads-up full training set has 80,000 simulated hands from 400 distinct bots,
four times Step 48's training volume. Calibration and held-out cohorts are generated
separately, with a different seed stream from Step 48. A six-player fit evaluates
transfer to the same 13 Pluribus professionals as Step 48. That public benchmark
is descriptive because it has already been scored. The owner's data is outside the
experiment.

At each history length (0, 30, 100, 300), score the same later decisions. Fit
temperatures on synthetic calibration data. Primary quality measure is log loss
at the 100-hand checkpoint. Average by player and then by league and use paired t
intervals over the independent leagues. The matched speed comparison trains the
residual MLP on the same half-size heads-up set, with the same PyTorch build,
batch size, epochs and seed, on the laptop CPU and CUDA GPU. Warm both devices
first and synchronize CUDA before ending its fit timer. Report fit time separately
from simulation, import and prediction. Use deterministic PyTorch operators and
the math attention kernel on both devices.

Develop on seeds 98 and 99, with 150 simulated hands per player and three epochs.
In both development runs the residual model led the compact model and tree in
both heads-up cohorts at 100 prior hands. The ordered Transformer was less
consistent across the small development samples. The GPU finished the matched
residual fit faster in both development runs.

Pre-registered seed-2026 run. At two seats generate 80,000 training hands, 4,000
calibration hands, and 22,400 test hands across 16 independent leagues (8 per
cohort). At six seats use 12,000 training and 2,000 calibration hands. Simulated
opponents each play 400 hands, with decisions from hands 301–400 used for testing.
The residual scale comparison uses 40,000 versus 80,000 training hands. Train all
neural models for 12 epochs with batch size 1,024.

P1. The synchronized CUDA residual fit on 40,000 hands is at least twice as fast
    as the identical CPU fit.
P2. At 100 prior hands, the residual model has lower mean log loss than the compact
    MLP in both heads-up cohorts.
P3. At 100 prior hands, its mean gain over the boosted tree is positive in both
    heads-up cohorts.
P4. The full-data residual model improves over the half-data residual model by
    at least 0.005 nats per decision at 100 prior hands on held-out archetypes.

The residual model is the preselected candidate for a later exploitation study.
Require both paired 95% intervals against the tree to be strictly positive at
100 hands to advance it. Transformer and human-transfer comparisons are secondary.
Reproduce with CUDA PyTorch 2.14.1 and
``python -m experiments.holdem_action_scaling --seed 2026``.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.common import RESULTS_ROOT, derive_seeds, run_metadata, save_json
from experiments.holdem_action_learning import (
    HISTORY,
    LEAGUE_PLAN,
    _group_means,
    examples,
    fit_and_predict,
    generate,
    load_humans,
    summarize,
)
from poker_lab.evaluation.intervals import t_interval
from poker_lab.evaluation.metrics import per_row_log_loss

OUT = RESULTS_ROOT / "phase3" / "holdem_action_scaling"
PLAN = tuple(
    (split, {"train": 40, "train6": 6}.get(split, leagues), size, per_archetype)
    for split, leagues, size, per_archetype in LEAGUE_PLAN
)
MODELS = {
    "tree": "compact",
    "compact": "compact",
    "residual": "residual",
    "attention": "attention",
}
BATCH_SIZE = 1024
EPOCHS = 12
COHORTS = ("archetypes", "off_family")
SEED_NAMESPACE = 4901


def setup_device(device: str) -> dict:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA requested, but this PyTorch build ({torch.__version__}) cannot access a CUDA GPU"
        )
    return {
        "accelerator": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "vram_mib": torch.cuda.get_device_properties(0).total_memory / 2**20
        if device == "cuda"
        else None,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if device == "cuda" else None,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "cpu_threads": torch.get_num_threads(),
    }


def warm_residual(data, device: str, seed: int) -> None:
    from poker_lab.profiling.neural_actions import NeuralActionPredictor

    fit = NeuralActionPredictor(
        recurrent=False,
        seed=seed,
        epochs=1,
        architecture="residual",
        device=device,
        batch_size=BATCH_SIZE,
    )
    x, seq, y = data.context[:BATCH_SIZE], data.prefix[:BATCH_SIZE], data.y[:BATCH_SIZE]
    fit.fit(x, seq, y)
    fit.logits(x, seq)


def compare_models(data, probabilities, players) -> dict:
    result = summarize(data, probabilities, players)
    loss = {name: per_row_log_loss(data.y, p) for name, p in probabilities.items()}
    for name, row in result["models"].items():
        improvement, _ = _group_means(loss["compact"] - loss[name], data)
        row["gain_vs_compact"] = t_interval(improvement).as_dict()
    if "residual_half" in loss:
        improvement, _ = _group_means(loss["residual_half"] - loss["residual"], data)
        result["models"]["residual"]["gain_vs_half"] = t_interval(improvement).as_dict()
    return result


def benchmark(pools, human, device: str, seed: int, quick: bool):
    from threadpoolctl import threadpool_limits
    from torch.nn.attention import SDPBackend, sdpa_kernel

    history = (0, 10, 30, 100) if quick else HISTORY
    epochs = 3 if quick else EPOCHS
    train = {k: examples(pools[k], history, seed) for k in ("train", "train_half", "train6")}
    calibration = {
        seats: examples(pools[key], history, seed)
        for seats, key in ((2, "calibration"), (6, "calibration6"))
    }
    test_pools = {name: pools[name] for name in COHORTS}
    if human is not None:
        test_pools["pluribus"] = human
    by_fit = {
        size: {
            (name, h): examples(pool, history, seed, h, limit=100 if size == 2 else None)
            for name, pool in test_pools.items()
            if (name == "pluribus") == (size == 6)
            for h in history
        }
        for size in (2, 6)
    }
    all_probs = defaultdict(dict)
    diagnostics = {}
    with threadpool_limits(limits=3), sdpa_kernel(SDPBackend.MATH):
        for warm_device in dict.fromkeys(("cpu", device)):
            warm_residual(train["train_half"], warm_device, seed)
        for seats, evaluate in by_fit.items():
            if not evaluate:
                continue
            choices = MODELS | ({"residual_half": "residual"} if seats == 2 else {})
            for model, architecture in choices.items():
                use = "train6" if seats == 6 else "train"
                if model == "residual_half":
                    use = "train_half"
                fit_device = "cpu" if model == "tree" else device
                print(f"Fitting {seats}-player {model} on {fit_device}", flush=True)
                scores, temperature, resources = fit_and_predict(
                    train[use],
                    calibration[seats],
                    evaluate,
                    model,
                    seed,
                    epochs,
                    device=fit_device,
                    architecture=architecture,
                    batch_size=BATCH_SIZE,
                    record_resources=True,
                )
                diagnostics[f"{seats}_{model}"] = {
                    **resources,
                    "temperature": temperature,
                    "device": fit_device,
                    "training_decisions": len(train[use].y),
                }
                for key, probabilities in scores.items():
                    all_probs[key][model] = probabilities
        if device == "cuda":
            print("Timing the identical half-size residual fit on CPU", flush=True)
            _, _, resources = fit_and_predict(
                train["train_half"],
                calibration[2],
                {},
                "residual_half",
                seed,
                epochs,
                architecture="residual",
                batch_size=BATCH_SIZE,
                record_resources=True,
            )
            diagnostics["2_residual_half_cpu_timing"] = {
                **resources,
                "device": "cpu",
                "training_decisions": len(train["train_half"].y),
            }
    return {
        name: {
            str(h): compare_models(
                by_fit[6 if name == "pluribus" else 2][name, h],
                all_probs[name, h],
                pool.players,
            )
            for h in history
        }
        for name, pool in test_pools.items()
    }, diagnostics


def registered_outcomes(scores, models):
    cpu = models["2_residual_half_cpu_timing"]["train"]
    gpu = models["2_residual_half"]["train"]
    at_100 = [scores[name]["100"]["models"]["residual"] for name in COHORTS]
    checks = {
        "P1": cpu / gpu >= 2.0,
        "P2": all(row["gain_vs_compact"]["estimate"] > 0 for row in at_100),
        "P3": all(row["gain_vs_tree"]["estimate"] > 0 for row in at_100),
        "P4": at_100[0]["gain_vs_half"]["estimate"] >= 0.005,
    }
    return checks, all(row["gain_vs_tree"]["lower"] > 0 for row in at_100), cpu / gpu


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument("--quick", action="store_true", help="small synthetic development run")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.quick:
        if args.seed not in (98, 99) or args.out.resolve() == OUT.resolve():
            parser.error("quick runs need seed 98 or 99 and a development output folder")
    elif args.seed != 2026 or args.device != "cuda":
        parser.error("the registered run uses seed 2026 and CUDA")
    path = args.out / "action_scaling.json"
    if not args.quick and path.exists():
        parser.error("the registered result already exists there")
    if not args.quick and run_metadata(args.seed, {})["git"]["dirty"] is not False:
        parser.error("the registered run requires a clean Git checkout")

    started = time.perf_counter()
    hardware = setup_device(args.device)
    data_seed, model_seed = derive_seeds(
        int(np.random.SeedSequence([args.seed, SEED_NAMESPACE]).generate_state(1)[0]), 2
    )
    meta = run_metadata(
        args.seed,
        {
            "quick": args.quick,
            "device": args.device,
            "workers": args.workers,
            "batch_size": BATCH_SIZE,
            "epochs": 3 if args.quick else EPOCHS,
            "plan": PLAN,
            "history": (0, 10, 30, 100) if args.quick else HISTORY,
            "data_seed": data_seed,
            "model_seed": model_seed,
            "hardware": hardware,
        },
    )
    pools = generate(data_seed, args.workers, args.quick, plan=PLAN)
    simulated = time.perf_counter()
    human, source = (None, None) if args.quick else load_humans(args.workers)
    imported = time.perf_counter()
    scores, models = benchmark(pools, human, args.device, model_seed, args.quick)
    done = time.perf_counter()
    result = {
        "meta": meta,
        "pluribus": source,
        "scores": scores,
        "models": models,
        "data": {
            k: {"hands": p.hands, "players": len(p.players), "decisions": len(p.rows)}
            for k, p in pools.items()
        },
        "seconds": {
            "simulation_and_setup": simulated - started,
            "public_import": imported - simulated,
            "fit_calibrate_and_score": done - imported,
        },
    }
    if not args.quick:
        checks, advance, speedup = registered_outcomes(scores, models)
        result.update(predictions=checks, advance_residual=advance, cpu_cuda_fit_ratio=speedup)
    print(f"Saved {save_json(result, path)}", flush=True)


if __name__ == "__main__":
    main()
