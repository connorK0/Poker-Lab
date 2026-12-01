import numpy as np

from experiments.holdem_continuation import compare_values


def test_rollout_selector_is_scored_on_the_other_half_of_the_draws():
    outcomes = {
        "natural": np.array([[10, 17, 8], [-3, -7, 5]]),
        "flop": np.array([[0, 5, -1], [0, -1, 5]]),
        "turn": np.array([[0, -1, 4], [0, -1, 4]]),
        "checkdown": np.array([[0, 3, 1], [0, 3, 1]]),
    }
    result = compare_values(["check_call", "half", "pot"], 0, np.array([0, 3, 1]), outcomes)
    assert result["gain"] == {"shallow": 1.5, "flop": -3, "turn": 3}
    assert result["error"] == {"shallow": 5.25, "flop": 8.25, "turn": 5.25}
