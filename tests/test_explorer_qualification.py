"""The qualification section can render the registered report without loading files."""

import pytest

from experiments.explorer.phase3 import holdem_qualification
from experiments.holdem_qualification import (
    ADAPTIVE_PAIRS,
    ARCHETYPES,
    PLAYERS,
    decide,
    pooled_counts,
    summarize_cohort,
    summarize_duels,
)
from poker_lab.evaluation.intervals import t_interval
from tests.test_explorer import _check_chart


def _qualification(qualified, *, step65=False):
    labels = {
        "stationary": [str(style) for style in ARCHETYPES],
        "adapting": [f"{start}_to_{end}" for start, end in ADAPTIVE_PAIRS],
    }
    rows = []
    for cohort, names in labels.items():
        for i, label in enumerate(names * 2):
            computed = 0.25 + 0.05 * i
            if step65:
                risk_gap = 0.30
            elif cohort == "adapting" and not qualified:
                risk_gap = -0.05
            else:
                risk_gap = 0.20 + 0.05 * (i % 2)
            rows.append(
                {
                    "cohort": cohort,
                    "label": label,
                    "win": {"risk": computed + risk_gap, "computed": computed, "pot_odds": 0.3},
                    "hands": dict.fromkeys(PLAYERS, 50.0),
                    "capped": dict.fromkeys(PLAYERS, 0),
                    "ms": dict.fromkeys(PLAYERS, 1.0),
                    "counts": {player: {} for player in PLAYERS},
                    "switches": dict.fromkeys(PLAYERS, 0.0),
                }
            )
    wins = {
        "risk_vs_computed": [0.0] * 6 + [0.5] * 2 if step65 or not qualified else [1.0] * 8,
        "risk_vs_pot_odds": [0.5] * 8 if step65 else [1.0] * 7 + [0.5],
        "computed_vs_pot_odds": [0.5] * 4 + [1.0] * 4,
    }
    by_cohort = {cohort: [row for row in rows if row["cohort"] == cohort] for cohort in labels}
    return {
        "metadata": {
            "seed": 2026,
            "config": {"plan": {"stationary": 2, "adapting": 2, "pairs": 10, "duels": 8}},
        },
        "network_sha256": "0" * 64,
        "seconds": 0.0,
        "cohorts": {cohort: summarize_cohort(group) for cohort, group in by_cohort.items()},
        "duels": summarize_duels([{"wins": wins, "capped": dict.fromkeys(wins, 0)}]),
        "decisions": {cohort: pooled_counts(group) for cohort, group in by_cohort.items()},
        "played": rows,
    }


@pytest.mark.parametrize("qualified", [True, False], ids=["passes", "fails"])
def test_holdem_qualification(qualified):
    qualification = _qualification(qualified)
    baseline = _qualification(qualified, step65=True)
    checks, passed = decide(qualification)
    assert passed is qualified
    result = {
        "metadata": qualification["metadata"],
        "qualification": qualification,
        "decision": {"checks": checks, "qualified": passed},
    }
    sec = holdem_qualification(result, {"qualification": baseline})

    assert sec["id"] == "holdem-qualification"
    assert sec["sources"] == [
        "experiments/results/phase3/holdem_qualification/report.json",
        "experiments/results/phase3/holdem_qualification/step65.json",
    ]
    (show,) = sec["controls"]
    assert show["label"] == "Show"
    assert [o["label"] for o in show["options"]] == ["Against bots", "Head to head", "By opponent"]
    assert set(sec["views"]) == {o["value"] for o in show["options"]}
    assert show["default"] in sec["views"]
    for key, selected in sec["views"].items():
        for chart in selected["charts"]:
            _check_chart(chart, sec["tables"], f"{sec['id']}/{key}")

    levels, gaps = sec["views"]["bots"]["charts"]
    assert len(levels["rows"]) == 4
    assert len(gaps["rows"]) == 3
    assert [(r["axis"], r["value"]) for r in gaps["refs"]] == [("x", 0)]
    for cohort, gap_series in zip(("stationary", "adapting"), gaps["series"], strict=True):
        paired = t_interval(
            [
                row["win"]["risk"] - earlier["win"]["risk"]
                for row, earlier in zip(qualification["played"], baseline["played"], strict=True)
                if row["cohort"] == cohort
            ]
        )
        assert gap_series["values"][1] == pytest.approx(
            [paired.estimate, paired.lower, paired.upper], rel=0.001
        )

    (duels,) = sec["views"]["duels"]["charts"]
    assert len(duels["rows"]) == 5
    assert [(r["axis"], r["value"]) for r in duels["refs"]] == [("x", 0.5)]
    assert [cell[0] for cell in duels["series"][0]["values"]] == [
        1.0 if qualified else 0.125,
        0.9375,
        0.125,
        0.5,
        0.75,
    ]
    (styles,) = sec["views"]["style"]["charts"]
    assert len(styles["rows"]) == 7
    assert len(styles["series"]) == 3
    assert "Maniac to Calling station" in styles["rows"]

    decision, duel_summary, _, _ = sec["takeaways"]
    assert "seed 2026 and run once" in decision
    assert "Q3 held, Q4 held" in decision
    if qualified:
        assert "Q1 held, Q2 held" in decision
        assert "network qualified" in decision
    else:
        assert "Q1 failed, Q2 failed" in decision
        assert "network failed to qualify" in decision
    assert f"was {'100.00%' if qualified else '12.50%'}" in duel_summary
    assert "Step 65's was 12.50%" in duel_summary
