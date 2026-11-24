import numpy as np
import pytest

from poker_lab.exploit.lbr.drift import ActionDrift, ResidualCalibration


def test_calibration_uses_only_observed_hands_and_has_a_scale_floor():
    observations = [None, np.array([0.5, -0.5, 0.0]), np.array([0.7, -0.7, 0.0])]
    fit = ResidualCalibration.fit(observations)
    assert fit.center == pytest.approx((0.6, -0.6, 0.0))
    assert fit.scale == pytest.approx((0.15, 0.15, 0.15))


def test_drift_latches_the_first_completed_hand_crossing():
    fit = ResidualCalibration((0.0, 0.0, 0.0), (0.2, 0.2, 0.2))
    monitor = ActionDrift(fit, threshold=3)
    for residual in (None, np.zeros(3), np.array([-0.4, 0.4, 0.0]), None):
        monitor.observe(residual)
    assert monitor.first_alarm is None
    monitor.observe(np.array([-0.4, 0.4, 0.0]))
    assert monitor.first_alarm == 5
    monitor.observe(np.array([0.7, -0.7, 0.0]))
    assert monitor.first_alarm == 5
    assert monitor.scores[:5] == pytest.approx([0, 0, 1.75, 1.75, 3.5])
