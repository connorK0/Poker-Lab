import numpy as np
import pytest

from experiments.holdem_label_stability import (
    SUBSETS,
    counts_for,
    decide,
    reliability,
    stability,
)


def test_split_halves_score_each_choice_on_the_other_half():
    # Columns: check/call (the reference), half-pot, pot. Rows: four paired draws.
    results = np.array([[1, 5, 0], [1, -1, 2], [0, -4, 4], [2, 10, 0]], dtype=float)
    out = stability(results, 0, (1, 2))
    # Gains over check/call: first half [[4, -1], [-2, 1]], second half [[-4, 4], [8, -2]].
    assert out["mean"] == [0, 1.5, 0.5]
    one, two = out["splits"]["1"], out["splits"]["2"]
    assert (one["a"], one["b"]) == ([4, -1], [-4, 4])
    # Draw 1 picks half-pot, worth 2 on the second half; draw 3 picks pot, worth 0 on the first.
    assert one["choice_gain"] == 1
    assert not one["agree"]
    # Two draws per half: both halves pick half-pot, worth 2 and 1 on the other half.
    assert (two["a"], two["b"]) == ([1, 0], [2, 1])
    assert two["choice_gain"] == 1.5
    assert two["agree"]


def test_reliability_pools_one_opponents_decisions_by_street():
    def spot(street, facing_bet, stacks, a, b):
        splits = {"1": {"a": a, "b": b}}
        return {
            "street": street,
            "facing_bet": facing_bet,
            "starting_stacks": stacks,
            "raw": {"splits": splits},
        }

    spots = [
        spot("flop", False, [200, 200], [1, 2], [1, 2]),
        spot("river", True, [40, 360], [3, 0], [0, 3]),
    ]
    out = reliability(spots, "raw", (1,))
    assert out["flop"]["1"] is None  # two labels are too few for a correlation
    assert out["preflop"]["1"] is None
    assert out["stacks_20_180"]["1"] is None
    pooled = np.corrcoef([1, 2, 3, 0], [1, 2, 0, 3])[0, 1]
    assert out["all"]["1"] == pytest.approx(pooled)
    assert set(out) == {
        "all",
        "preflop",
        "flop",
        "turn",
        "river",
        "free_check",
        "facing_bet",
        "stacks_100_100",
        "stacks_20_180",
        "stacks_180_20",
    }


def test_draw_counts_double_up_to_the_half():
    assert counts_for(8) == (1, 2, 4, 8)
    assert counts_for(64)[-1] == 64


def test_rule_takes_the_fewest_draws_that_are_reliable_and_close_to_64():
    def cell(estimate, upper=None):
        return {
            "estimate": estimate,
            "lower": estimate,
            "upper": estimate if upper is None else upper,
        }

    def stats(reliability, shortfall):
        return {
            "reliability": {n: cell(r) for n, r in reliability.items()},
            "shortfall": {n: cell(est, up) for n, (est, up) in shortfall.items()},
        }

    counts = ("8", "16", "32", "64")
    summary = {
        "allin_ev": {
            # 16 draws are reliable enough but lose too much; 32 draws pass both tests.
            "all": stats(
                dict(zip(counts, (0.6, 0.85, 0.9, 0.95), strict=True)),
                {"8": (0.5, 0.7), "16": (0.3, 0.4), "32": (0.1, 0.2)},
            ),
            "free_check": stats({"32": 0.7}, {}),
            "facing_bet": stats({"32": 0.8}, {}),
            **{
                street: stats({"64": r}, {})
                for street, r in zip(SUBSETS[1:5], (0.5, 0.9, 0.9, 0.95), strict=True)
            },
        },
        "allin_ev_minus_raw": {"reliability": {"16": cell(0.05)}},
    }
    checks, draws = decide(summary)
    assert draws == 32
    assert checks == {"P1": True, "P2": True, "P3": True, "P4": True}
