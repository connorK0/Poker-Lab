"""Correct the computed opponent's score in the two betting-network studies (post hoc).

Both studies kept one computed opponent for all of a test opponent's decisions. Its range
tracking restarts only when the hand id changes, and every test decision was dealt at a new
table whose only hand has the same id. After the first decision it therefore chose from a
range left over from an earlier hand. ``holdem_betting_model.evaluate`` now builds a new
computed opponent for each decision.

This run repeats the registered seed-2026 test decisions with that fix. The pilot (Step 63)
is relabeled and refitted in full. The scaled study reuses its saved network and replays
only its test decisions. Choosers the bug could not touch (the network, pot odds, the
known-policy look-ahead and the oracle) must reproduce their published gains, which shows
that the decisions are the same; otherwise the run stops.

The correction was planned after both results were seen, so it is post hoc. On the same
check, development seeds 98 and 99 (40 test opponents each) moved the network's gain over
the computed opponent from +0.65 to -0.09 bb [-0.29, +0.11] and from +0.69 to +0.08 bb
[-0.07, +0.22]. The studies' advance rules are re-read with the corrected numbers: both
paired lower bounds, over the computed opponent and over pot odds, must be above zero.

Run with ``python -m experiments.holdem_betting_correction --workers 4``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import experiments.holdem_betting_model as pilot
import experiments.holdem_betting_scaled as scaled
from experiments.common import RESULTS_ROOT, positive_int, run_metadata, save_json

SEED = 2026
PHASE3 = RESULTS_ROOT / "phase3"
UNAFFECTED = ("network", "pot_odds", "known", "oracle")
TOLERANCE = 1e-3  # bb; the pilot's networks are refitted, so allow floating-point drift


def check_unaffected(published, corrected):
    """The largest change in a gain the bug could not touch; raise if it is material."""
    drift = {
        name: max(
            abs(published["gain"][name][k] - corrected["gain"][name][k])
            for k in ("estimate", "lower", "upper")
        )
        for name in UNAFFECTED
    }
    if max(drift.values()) > TOLERANCE:
        raise ValueError(f"not the same decisions as the published run: {drift}")
    return drift


def advances(result):
    gaps = result["gaps"]
    return (
        gaps["network_minus_computed"]["lower"] > 0 and gaps["network_minus_pot_odds"]["lower"] > 0
    )


def entry(published, corrected, fallback_share):
    return {
        "published": published,
        "corrected": corrected,
        "unaffected_drift": check_unaffected(published, corrected),
        "computed_fallback_share": fallback_share,
        "advance_published": advances(published),
        "advance_corrected": advances(corrected),
    }


def fallback_share(tests):
    rows = [r for t in tests for r in t["rows"]]
    return float(np.mean([r["choices"]["computed"] == r["choices"]["pot_odds"] for r in rows]))


def correct_scaled(workers):
    folder = PHASE3 / "holdem_betting_scaled"
    raw = (folder / "report.json").read_bytes()
    report = json.loads(raw)
    weights = folder / "network.npz"
    with np.load(weights, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    jobs = [
        j
        for j in scaled.jobs_for(SEED, scaled.PLANS["full"], scaled.DRAWS["full"])
        if j.role == "test"
    ]
    tests = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(pilot.evaluate, jobs):
            tests.append(result)
            print(f"Scaled study: opponent {len(tests)}/{len(jobs)}", flush=True)
    corrected = pilot.assess(tests, scaled.predictor(arrays))
    return {
        "published_sha256": hashlib.sha256(raw).hexdigest(),
        "network_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        **entry(report["results"][report["primary"]], corrected, fallback_share(tests)),
    }


def correct_pilot(workers):
    raw = (PHASE3 / "holdem_betting_model" / "report.json").read_bytes()
    report = json.loads(raw)
    result = pilot.run(SEED, workers, False)
    return {
        "published_sha256": hashlib.sha256(raw).hexdigest(),
        **entry(
            report["results"]["full"], result["results"]["full"], result["computed_fallback_share"]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=positive_int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    path = args.out or PHASE3 / "holdem_betting_correction" / "report.json"
    if path.exists():
        parser.error("the correction already exists")
    metadata = run_metadata(SEED, {"workers": args.workers, "tolerance_bb": TOLERANCE})
    studies = {"scaled": correct_scaled(args.workers), "pilot": correct_pilot(args.workers)}
    print(f"Saved {save_json({'metadata': metadata, 'studies': studies}, path)}", flush=True)


if __name__ == "__main__":
    main()
