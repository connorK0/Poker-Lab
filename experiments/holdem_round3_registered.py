"""The registered round-3 study: train the betting network on duels, then qualify it in matches.

Step 65's risk network beat the computed opponent against bots, but the full-match
qualification's development runs found it losing about 86% of head-to-head matches to that
opponent (first-player share 0.136 and 0.144 on seeds 98 and 99). Round 3
(``experiments.holdem_betting_round3``) adds training decisions from duels against an equal mix of
the computed player, pot odds and the network itself. Its design was chosen post hoc on seed 98.
A first full development run on both seeds was set aside for a flaw in how decisions were picked
(see that module); the corrected full runs at commit 47d169f gave, for seeds 98 and 99:

* match wins, round 3 minus computed: +0.077 [+0.057, +0.097] and +0.104 [+0.083, +0.125]
  against adapting bots, +0.084 [+0.063, +0.106] and +0.080 [+0.061, +0.099] against stationary;
* duel share against the computed opponent 0.779 [0.751, 0.806] and 0.611 [0.578, 0.644], and
  against pot odds 0.655 [0.624, 0.686] and 0.736 [0.707, 0.765];
* match wins, round 3 minus Step 65's network against the same bots: -0.068 and -0.067
  (stationary), -0.075 and -0.067 (adapting).

Everything is frozen from here on. Registered for seed 2026, once, in the full configuration:

* ``--part round3`` starts from Step 65's registered risk network and its bot rows (SHA-256
  below), trains two round-3 iterations (1,500 training and 249 validation duel decisions each, 16
  draws, the second keeping the first's rows), and qualifies the second iteration's network. No
  other network is tried, and the first iteration's is not evaluated.
* ``--part step65`` runs the same qualification, with the same opponents and decks, for Step
  65's network, as a reference.

The qualification (``experiments.holdem_qualification``, full plan) plays whole matches from 100
bb: 120 stationary and 120 adapting opponents, 10 decks from both seats each, and 400 duel decks
from both seats. Opponents, or duel decks, are the units; 95% t intervals. In the reports the
player named ``risk`` is the network under test. At the development standard deviations (0.11 to
0.12 per opponent, 0.28 to 0.33 per deck) the standard errors are about 0.011 and 0.016.

Q1. Adapting bots, match wins, round 3 minus computed: lower bound above 0 (predicted +0.09).
Q2. Duel share against the computed opponent: lower bound above 0.5 (predicted 0.70; the least
    certain, since the two development networks differ by 0.17).
Q3. Duel share against pot odds: lower bound above 0.5 (predicted 0.70).
Q4. Stationary bots, match wins, round 3 minus computed: lower bound above 0 (predicted +0.08).
The network qualifies as the practice page's learned opponent only if all four hold.

Secondary, with no decision attached: round 3 minus Step 65 in match wins, paired by opponent
(predicted about -0.07 in both cohorts, upper bound below 0: robustness has a price against
bots); Step 65's duel share against the computed opponent (about 0.14, upper bound below 0.5);
wins by opponent style; decisions by street and depth; decision times; capped matches.

Limits: the bots are the family the networks train against; the computed opponent and pot odds
are also training opponents, so Q2 and Q3 show the weakness is repaired, not that no other
opponent can find a new one; matches start at 100 bb and stop at 400 hands; no human plays.

Run with ``python -m experiments.holdem_round3_registered --part round3 --network <risk.npz>
--rows <rows.npz>`` and ``--part step65 --network <risk.npz>``, which write to
``experiments/results/phase3/holdem_qualification/``.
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
