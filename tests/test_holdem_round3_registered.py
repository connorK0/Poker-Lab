import json
import sys

import numpy as np
import pytest

from experiments import holdem_round3_registered as reg
from poker_lab.strategy.betting_network import WEIGHTS, WEIGHTS_SHA256


def test_study_trains_two_chained_iterations_then_qualifies_the_last(tmp_path, monkeypatch):
    calls = []

    def fake_round3(seed, network, rows, workers, mode, out, earlier, iteration, opponents):
        calls.append((network, earlier, iteration, opponents))
        (out.parent / "round3.npz").write_bytes(b"net%d" % iteration)
        (out.parent / "duel_rows.npz").write_bytes(b"rows%d" % iteration)
        return {"iteration": iteration}

    def cell(lower):
        return {"estimate": 0.1, "lower": lower, "upper": 0.2}

    def fake_qualify(seed, network, workers, mode):
        calls.append(network)
        gaps = {"gaps": {"risk_minus_computed": cell(0.05)}}
        return {
            "cohorts": {"stationary": gaps, "adapting": gaps},
            "duels": {
                "share_minus_half": {"risk_vs_computed": cell(0.05), "risk_vs_pot_odds": cell(-1)}
            },
        }

    monkeypatch.setattr(reg.round3, "run", fake_round3)
    monkeypatch.setattr(reg.qualification, "run", fake_qualify)
    rows = tmp_path / "rows.npz"
    rows.write_bytes(b"rows")
    result = reg.study("round3", 98, WEIGHTS, rows, 1, "quick", tmp_path)
    first, second = tmp_path / "iteration1", tmp_path / "iteration2"
    mix = ("computed", "pot_odds", "self")
    assert calls == [
        (WEIGHTS, (), 1, mix),
        (first / "round3.npz", (first / "duel_rows.npz",), 2, mix),
        second / "round3.npz",
    ]
    assert result["decision"]["checks"] == {"Q1": True, "Q2": True, "Q3": False, "Q4": True}
    assert result["decision"]["qualified"] is False

    calls.clear()  # a restart reuses the finished iterations and only qualifies again
    again = reg.study("round3", 98, WEIGHTS, rows, 1, "quick", tmp_path)
    assert calls == [second / "round3.npz"]
    assert again["iterations"] == result["iterations"]
    (first / "round3.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="do not match"):
        reg.study("round3", 98, WEIGHTS, rows, 1, "quick", tmp_path)

    calls.clear()
    reference = reg.study("step65", 98, WEIGHTS, None, 1, "quick", tmp_path)
    assert calls == [WEIGHTS]
    assert "decision" not in reference


def test_the_run_accepts_only_the_registered_inputs(tmp_path, monkeypatch, capsys):
    # The shipped network stands in for Step 65's, which is not in the repository.
    monkeypatch.setattr(reg, "RISK_SHA256", WEIGHTS_SHA256)
    other = tmp_path / "other.npz"
    np.savez(other, x=np.zeros(1))
    base = ["prog", "--out", str(tmp_path)]
    for extra, message in (
        (["--part", "step65", "--network", str(other)], "Step 65 risk network"),
        (["--part", "round3", "--network", str(WEIGHTS)], "Step 65 bot rows"),
        (["--part", "round3", "--network", str(WEIGHTS), "--rows", str(other)], "bot rows"),
    ):
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit):
            reg.main()
        assert message in capsys.readouterr().err
    (tmp_path / "step65.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", [*base, "--part", "step65", "--network", str(WEIGHTS)])
    with pytest.raises(SystemExit):
        reg.main()
    assert "already exists" in capsys.readouterr().err


def test_the_page_ships_the_network_that_qualified():
    report = json.loads((reg.OUT / "report.json").read_text(encoding="utf-8"))
    reference = json.loads((reg.OUT / "step65.json").read_text(encoding="utf-8"))
    assert report["metadata"]["seed"] == reference["metadata"]["seed"] == reg.SEED
    for part in (report, reference):
        assert part["inputs"]["network_sha256"] == reg.RISK_SHA256
    checks, qualified = reg.qualification.decide(report["qualification"])
    assert report["decision"] == {"checks": checks, "qualified": qualified}
    assert qualified is True
    assert report["qualification"]["network_sha256"] == WEIGHTS_SHA256
    assert report["iterations"][-1]["files"]["round3"] == WEIGHTS_SHA256
