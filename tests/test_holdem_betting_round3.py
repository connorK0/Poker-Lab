import numpy as np
import pytest

from experiments import holdem_betting_round3 as r3
from experiments.holdem_betting_model import HEADS
from poker_lab.exploit.lbr.equity import cards_to_ids, combo_cards


@pytest.fixture(scope="module")
def arrays():
    from poker_lab.strategy.betting_network import load_weights

    return load_weights()


def test_duel_spot_is_a_raise_decision_with_the_real_hidden_cards(arrays):
    spot, combo = r3.duel_spot(arrays, np.random.default_rng(3))
    assert spot.legal.can_bet_or_raise
    hidden = set(combo_cards(int(combo)))
    assert not hidden & {*spot.hole_cards, *spot.public.board}
    assert len(cards_to_ids(tuple(hidden))) == 2


def test_duel_label_scores_every_legal_head(arrays):
    spot, combo = r3.duel_spot(arrays, np.random.default_rng(4))
    label = r3.label_duel(spot, combo, arrays, 1, 7)
    assert label["target"].shape == label["risk_target"].shape == (len(HEADS),)
    assert label["mask"].any()
    assert np.all(label["target"][~label["mask"]] == 0)
    again = r3.label_duel(spot, combo, arrays, 1, 7)
    np.testing.assert_array_equal(label["risk_target"], again["risk_target"])


def test_earlier_duel_rows_train_on_the_risk_target(tmp_path):
    rows = {
        f"{role}_{k}": np.arange(8, dtype=np.float32).reshape(2, 4) + i
        for i, role in enumerate(("train", "val"))
        for k in ("x", "target", "risk_target")
    }
    rows.update({f"{role}_mask": np.ones((2, 4), dtype=bool) for role in ("train", "val")})
    np.savez(tmp_path / "duel.npz", **rows)
    loaded = r3.load_duel_rows([tmp_path / "duel.npz"])
    assert len(loaded["train"]) == len(loaded["val"]) == 2
    np.testing.assert_array_equal(loaded["val"][1]["target"], rows["val_risk_target"][1])
