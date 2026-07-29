"""Fault injection: gyro drift ramp, magnetometer bias jump, sensor
dropout. Each function takes a sensor stream (list/array of raw
measurements or a sampling callable) and returns a modified version with
the fault applied over a configurable window.

Source grounding (guide Section 2.2 / Phase 5 item 20):
  - Sensor dropout duration (10 s) and the gyro drift-ramp target magnitude
    ([0.02, -0.015, 0.01] deg/s) are taken from the injected gyro bias and
    dropout duration used in Fault-Tolerant Spacecraft Attitude
    Determination using State Estimation Techniques, arXiv:2506.21016
    (June 2025).
  - Kinatas, E. and Hajiyev, C., "Adaptive Fault-Tolerant Multiplicative
    Attitude Filtering for Small Satellites," Int. J. Adaptive Control and
    Signal Processing, 39(1), 2025, tests magnetometer and sun-sensor
    faults with a probabilistic innovation-tracking adaptive filter; its
    abstract and metadata were accessible but the paper itself is
    paywalled, so its exact numeric fault magnitudes could not be pulled.
    Only the qualitative fault-type choice (magnetometer/sun-sensor faults)
    is attributed to it here.
  - The magnetometer bias-jump magnitude below is NOT taken from either
    paper (neither gives a directly transferable nT-scale figure -- the
    arXiv model's magnetometer noise is expressed in quaternion/covariance
    space, not raw vector nT). It is chosen independently as roughly 50x
    the LEMI-011B noise floor (0.7 nT rms, Section 2), large enough to be
    clearly detectable against sensor noise but not paper-sourced.
"""
import numpy as np

# arXiv:2506.21016 injected gyro bias vector (deg/s), used as the ramp's
# terminal magnitude.
GYRO_DRIFT_RAMP_TARGET_DEG_S = np.array([0.02, -0.015, 0.01])
GYRO_DRIFT_RAMP_TARGET_RAD_S = np.deg2rad(GYRO_DRIFT_RAMP_TARGET_DEG_S)

# arXiv:2506.21016 dropout duration.
DROPOUT_DURATION_S = 10.0

# Not paper-sourced (see module docstring): ~50x the LEMI-011B 0.7 nT rms
# noise floor.
MAGNETOMETER_BIAS_JUMP_NT = np.array([35.0, -35.0, 35.0])


def gyro_drift_ramp(omega_true_func, t_start, ramp_duration,
                     target_rad_s=GYRO_DRIFT_RAMP_TARGET_RAD_S):
    """Return a function of t that adds a linearly growing bias offset to
    the true angular velocity, ramping from 0 at t_start to
    `target_rad_s` at t_start + ramp_duration, then holding steady."""
    def faulted(t):
        omega = np.asarray(omega_true_func(t), dtype=float)
        if t <= t_start:
            return omega
        frac = min((t - t_start) / ramp_duration, 1.0)
        return omega + frac * target_rad_s
    return faulted


def magnetometer_bias_jump(B_true_inertial_func, t_jump,
                            jump_nT=MAGNETOMETER_BIAS_JUMP_NT):
    """Return a function of t that adds a step-change bias to the
    magnetometer's effective (inertial-frame) field reading at t_jump."""
    def faulted(t):
        B = np.asarray(B_true_inertial_func(t), dtype=float)
        if t < t_jump:
            return B
        return B + jump_nT
    return faulted


def sensor_dropout(sample_func, t_start, duration_s=DROPOUT_DURATION_S):
    """Return a function of t that returns None (no measurement available)
    for t in [t_start, t_start + duration_s), and the sensor's normal
    sample otherwise."""
    def faulted(t, *args, **kwargs):
        if t_start <= t < t_start + duration_s:
            return None
        return sample_func(t, *args, **kwargs)
    return faulted
