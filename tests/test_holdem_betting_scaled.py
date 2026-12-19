import numpy as np
import pytest

from experiments.common import derive_seeds
from experiments.holdem_betting_model import fit
from experiments.holdem_betting_scaled import (
    COMPARISONS,
    PRIMARY,
    decide,
    forward,
    jobs_for,
    pack,
    select_rows,
    train_ensemble,
)


def by_role(jobs, role):
    return [(j.params, j.seed, j.decisions) for j in jobs if j.role == role]


def test_a_smaller_plan_labels_a_prefix_of_a_larger_one():
    draws = {"train": 8, "val": 8, "test": 16}
    small = jobs_for(98, {"train": (2, 10), "val": (1, 5), "test": (1, 4)}, draws)
    large = jobs_for(98, {"train": (6, 10), "val": (1, 5), "test": (1, 4)}, draws)
    assert by_role(large, "train")[:10] == by_role(small, "train")
    # More training opponents leave the validation and test opponents unchanged.
    assert by_role(large, "val") == by_role(small, "val")
    assert by_role(large, "test") == by_role(small, "test")
    # Training opponents cycle through the archetypes, so every prefix is balanced.
    names = [j.label for j in large if j.role == "train"]
    assert names[:5] == names[5:10]
    assert len(set(names[:5])) == 5


def test_rows_are_the_first_opponents_and_decisions_with_the_chosen_labels():
    def row(i, k):
        return {"x": np.array([i, k]), "target": np.array([1.0]), "target_half": np.array([2.0])}

    targets = [{"rows": [row(i, k) for k in range(4)]} for i in range(3)]
    rows = select_rows(targets, 2, 3, "all")
    assert [r["x"].tolist() for r in rows] == [[i, k] for i in range(2) for k in range(3)]
    assert all(r["target"][0] == 1.0 for r in rows)
    half = select_rows(targets, 1, 4, "half")
    assert [r["target"][0] for r in half] == [2.0] * 4
    assert targets[0]["rows"][0]["target"][0] == 1.0  # the cached rows are not modified


def labeled(rng):
    x0 = rng.normal()
    return {
        "x": np.array([x0, rng.normal(), rng.normal()], dtype=np.float32),
        "target": np.array([0, 3 * x0, 0, -x0], dtype=np.float32),
        "mask": np.array([False, True, False, True]),
    }


def test_the_numpy_forward_pass_matches_the_trained_networks():
    rng = np.random.default_rng(0)
    train = [labeled(rng) for _ in range(300)]
    val = [labeled(rng) for _ in range(60)]
    arrays, infos = train_ensemble(train, val, seed=5, width=16)
    assert len(infos) == 5
    assert sum(k.endswith("_w0") for k in arrays) == 5
    probe = [labeled(rng) for _ in range(20)]
    # The same five seeds through the pilot's PyTorch predictor give the same averages.
    torch_mean = np.mean(
        [fit(train, val, s, width=16)[0](probe) for s in derive_seeds([5, 77], 5)], axis=0
    )
    numpy_mean = forward(arrays, np.stack([r["x"] for r in probe]))
    assert numpy_mean == pytest.approx(torch_mean, abs=1e-5)
    assert numpy_mean[:, 1] == pytest.approx([3 * r["x"][0] for r in probe], abs=0.5)


def test_packed_arrays_round_trip_through_an_npz_file(tmp_path):
    torch = pytest.importorskip("torch")
    from torch import nn

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    mean, std = torch.zeros(3), torch.ones(3)
    arrays = pack([(model, mean, std, {})], scale=2.0)
    np.savez_compressed(tmp_path / "network.npz", **arrays)
    with np.load(tmp_path / "network.npz") as loaded:
        restored = dict(loaded)
    x = np.array([[0.5, -1.0, 2.0]], dtype=np.float32)
    with torch.no_grad():
        expected = (model(torch.tensor(x)) * 2.0).numpy()
    assert forward(restored, x) == pytest.approx(expected, abs=1e-6)


def bounds(estimate, lower):
    return {"estimate": estimate, "lower": lower, "upper": 2 * estimate - lower}


def registered_report():
    comparisons = {f"{a}_minus_{b}": bounds(0.2, 0.05) for a, b in COMPARISONS}
    comparisons["opponents_all_minus_opponents_half"] = bounds(0.0, -0.1)
    comparisons["opponents_quarter_minus_opponents_eighth"] = bounds(0.12, -0.02)
    comparisons["opponents_all_minus_half_draws"] = bounds(0.05, -0.04)
    gaps = {"network_minus_computed": bounds(0.7, 0.4), "network_minus_pot_odds": bounds(1.8, 1.3)}
    return {"primary": PRIMARY, "comparisons": comparisons, "results": {PRIMARY: {"gaps": gaps}}}


@pytest.mark.parametrize(
    ("key", "field", "value", "failed"),
    [
        (f"{PRIMARY}_minus_opponents_eighth", "lower", -0.01, "S1"),
        ("opponents_all_minus_opponents_eighth", "lower", 0.0, "S2"),
        ("opponents_all_minus_opponents_half", "estimate", 0.12, "S3"),
        ("opponents_all_minus_half_draws", "estimate", 0.10, "S4"),
        ("width_128_minus_opponents_all", "estimate", 0.0, "S5"),
    ],
)
def test_each_prediction_reads_its_registered_comparison(key, field, value, failed):
    report = registered_report()
    checks, advance = decide(report)
    assert all(checks.values())
    assert advance
    report["comparisons"][key][field] = value
    checks, advance = decide(report)
    assert [name for name, held in checks.items() if not held] == [failed]
    # The predictions describe the study; they do not gate qualification.
    assert advance


@pytest.mark.parametrize("gap", ["network_minus_computed", "network_minus_pot_odds"])
def test_qualification_needs_both_lower_bounds_above_zero(gap):
    report = registered_report()
    report["results"][PRIMARY]["gaps"][gap]["lower"] = 0.0
    checks, advance = decide(report)
    assert all(checks.values())
    assert not advance
