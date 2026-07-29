import numpy as np

import faults


def test_gyro_drift_ramp_zero_before_start_reaches_target_and_holds():
    omega_true = lambda t: np.array([0.1, 0.1, 0.1])
    faulted = faults.gyro_drift_ramp(omega_true, t_start=10.0, ramp_duration=5.0,
                                      target_rad_s=np.array([1.0, -1.0, 0.5]))

    assert np.allclose(faulted(5.0), omega_true(5.0))
    assert np.allclose(faulted(10.0), omega_true(10.0))

    mid = faulted(12.5)
    expected_mid = omega_true(12.5) + 0.5 * np.array([1.0, -1.0, 0.5])
    assert np.allclose(mid, expected_mid)

    at_end = faulted(15.0)
    assert np.allclose(at_end, omega_true(15.0) + np.array([1.0, -1.0, 0.5]))

    after_end = faulted(30.0)
    assert np.allclose(after_end, omega_true(30.0) + np.array([1.0, -1.0, 0.5]))


def test_magnetometer_bias_jump_is_step_change():
    B_true = lambda t: np.array([20000.0, 0.0, 30000.0])
    jump = np.array([10.0, -10.0, 10.0])
    faulted = faults.magnetometer_bias_jump(B_true, t_jump=50.0, jump_nT=jump)

    assert np.allclose(faulted(49.9), B_true(49.9))
    assert np.allclose(faulted(50.0), B_true(50.0) + jump)
    assert np.allclose(faulted(100.0), B_true(100.0) + jump)


def test_sensor_dropout_withholds_measurements_only_during_window():
    calls = []

    def sample(t):
        calls.append(t)
        return np.array([1.0, 2.0, 3.0])

    faulted = faults.sensor_dropout(sample, t_start=20.0, duration_s=10.0)

    assert faulted(19.9) is not None
    assert faulted(20.0) is None
    assert faulted(25.0) is None
    assert faulted(29.9) is None
    assert faulted(30.0) is not None
