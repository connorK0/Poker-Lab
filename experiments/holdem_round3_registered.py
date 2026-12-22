"""Runner for the round-3 study: train the betting network on duels, then qualify it in matches.

Prepared, not yet registered: the predictions and the decision to run seed 2026 wait for the
development rerun on seeds 98 and 99.

``--part round3`` trains two iterations of ``experiments.holdem_betting_round3`` from Step 65's
registered risk network and its bot rows, then qualifies the second iteration's network with
``experiments.holdem_qualification``. ``--part step65`` runs the same qualification, with the same
opponents and decks, for Step 65's network. In the reports the player named ``risk`` is the
network under test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from experiments import holdem_betting_round3 as round3
from experiments import holdem_qualification as qualification
from experiments.common import RESULTS_ROOT, positive_int, run_metadata, save_json

SEED = 2026
RISK_SHA256 = "8ab9572bdcb14f37b3adb72372448d223b0c98f3277ece99539d43591bfb1639"
ROWS_SHA256 = "30d2c728f8b97cd08c5d1fb516d7e14a5a18cf12c533c0db7c0305a13c996264"
OUT = RESULTS_ROOT / "phase3" / "holdem_qualification"
ITERATIONS = 2


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train(seed, network, rows, workers, mode, out):
    """The two iterations: each one's network finishes the next one's hands.

    An iteration's report is written last and names its files, so a restart after an
    interruption reuses a finished iteration instead of training it again.
    """
    reports, earlier = [], []
    for iteration in range(1, ITERATIONS + 1):
        folder = out / f"iteration{iteration}"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "report.json"
        files = {name: folder / f"{name}.npz" for name in ("round3", "duel_rows")}
        if target.exists():
            report = json.loads(target.read_text(encoding="utf-8"))
            if report["files"] != {name: sha256(p) for name, p in files.items()}:
                raise ValueError(f"iteration {iteration}'s files do not match its report")
        else:
            report = round3.run(
                seed,
                network,
                rows,
                workers,
                mode,
                target,
                tuple(earlier),
                iteration,
                round3.OPPONENTS,
            )
            report["files"] = {name: sha256(p) for name, p in files.items()}
            save_json(report, target)
        reports.append(report)
        network = files["round3"]
        earlier.append(files["duel_rows"])
        print(f"Trained iteration {iteration}: {sha256(network)}", flush=True)
    return network, reports


def study(part, seed, network, rows, workers, mode, out):
    result = {
        "metadata": run_metadata(
            seed, {"workers": workers, "mode": mode, "plan": qualification.PLANS[mode]}
        ),
        "part": part,
        "inputs": {"network_sha256": sha256(network)},
    }
    if part == "round3":
        result["inputs"]["rows_sha256"] = sha256(rows)
        network, result["iterations"] = train(seed, network, rows, workers, mode, out)
    result["qualification"] = qualification.run(seed, network, workers, mode)
    if part == "round3":
        checks, qualified = qualification.decide(result["qualification"])
        result["decision"] = {"checks": checks, "qualified": qualified}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("round3", "step65"), required=True)
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--workers", type=positive_int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if sha256(args.network) != RISK_SHA256:
        parser.error("the registered run starts from the Step 65 risk network")
    if args.part == "round3" and (args.rows is None or sha256(args.rows) != ROWS_SHA256):
        parser.error("the registered run trains on the Step 65 bot rows")
    path = args.out / ("report.json" if args.part == "round3" else "step65.json")
    if path.exists():
        parser.error("the registered result already exists")
    args.out.mkdir(parents=True, exist_ok=True)
    result = study(args.part, SEED, args.network, args.rows, args.workers, "full", args.out)
    for cohort, cell in result["qualification"]["cohorts"].items():
        for name, c in {**cell["players"], **cell["gaps"]}.items():
            bounds = f"[{c['lower']:+.3f}, {c['upper']:+.3f}]"
            print(f"{cohort:11}{name:24}{c['estimate']:+.3f} {bounds}")
    for name, c in result["qualification"]["duels"]["first_player_share"].items():
        print(f"{'duel':11}{name:24}{c['estimate']:.3f} [{c['lower']:.3f}, {c['upper']:.3f}]")
    print(result.get("decision", "reference part: no decision"))
    print(f"Saved {save_json(result, path)}", flush=True)


if __name__ == "__main__":
    main()
