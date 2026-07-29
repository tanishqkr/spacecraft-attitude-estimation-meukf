import numpy as np

from ukf import MultiplicativeUKF
from detector import ChiSquareDetector
from sensors import MagnetometerModel
import faults


def _converged_ukf():
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    bias0 = np.zeros(3)
    P0 = np.diag([1e-6] * 3 + [1e-10] * 3)
    return MultiplicativeUKF(q0, bias0, P0)


def test_detector_does_not_fire_excessively_on_clean_run():
    rng = np.random.default_rng(0)
    ukf = _converged_ukf()
    mag = MagnetometerModel(noise_std_nT=0.7, rng=rng)
    detector = ChiSquareDetector(dof=3, confidence=0.95)
    B_true = np.array([20000.0, 5000.0, 30000.0])
    A_true = np.eye(3)
    R = np.diag([0.7 ** 2] * 3)

    n_updates = 500
    n_detected = 0
    for _ in range(n_updates):
        y = mag.sample(B_true, A_true)
        _, _, detected, _ = ukf.update_vector_adaptive(y, B_true, R, detector)
        n_detected += int(detected)

    false_alarm_rate = n_detected / n_updates
    # Nominal false-alarm rate at 95% confidence is ~5%; allow generous
    # slack for finite-sample variance without masking a broken detector.
    assert false_alarm_rate < 0.15, f"false alarm rate {false_alarm_rate} too high"


def test_detector_fires_within_bounded_latency_on_magnetometer_bias_jump():
    rng = np.random.default_rng(1)
    ukf = _converged_ukf()
    mag = MagnetometerModel(noise_std_nT=0.7, rng=rng)
    detector = ChiSquareDetector(dof=3, confidence=0.95)
    B_true = np.array([20000.0, 5000.0, 30000.0])
    A_true = np.eye(3)
    R = np.diag([0.7 ** 2] * 3)

    for _ in range(20):
        y = mag.sample(B_true, A_true)
        ukf.update_vector_adaptive(y, B_true, R, detector)

    B_faulted = B_true + faults.MAGNETOMETER_BIAS_JUMP_NT

    max_latency = 5
    detected_at = None
    for k in range(max_latency):
        y = mag.sample(B_faulted, A_true)
        _, _, detected, _ = ukf.update_vector_adaptive(y, B_true, R, detector)
        if detected:
            detected_at = k + 1
            break

    assert detected_at is not None, "fault was never detected within bounded latency"
    assert detected_at <= max_latency
