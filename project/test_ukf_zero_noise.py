"""Phase 4 -- the single most valuable bug-catching test in the project
(guide Section 4, Phase 4): run the full dynamics -> sensors -> UKF
pipeline with the simulated sensor noise switched off and confirm the
filter estimate exactly tracks ground truth attitude and (trivially, zero)
bias.

Note on "zero noise": the *simulated sensor* noise (gyro ARW/bias, mag/sun
noise) is set to zero so the measurements handed to the filter are exact.
The filter's own internal Q/R (its belief about measurement/process noise)
are kept at small representative nonzero values -- setting those to zero
too would make the innovation covariance singular (zero spread + zero R).
Since the data is exact, the innovation should be ~0 at every update
regardless of R, so the filter should still track truth to tight tolerance.
"""
import numpy as np

from dynamics import propagate, quat_normalize, quat_to_dcm
from earth_field import field_dipole, nominal_leo_position_km
from sensors import GyroModel, MagnetometerModel, SunSensorModel
from ukf import MultiplicativeUKF


def _quat_angle_error_rad(q1, q2):
    d = abs(np.dot(q1, q2))
    d = np.clip(d, -1.0, 1.0)
    return 2.0 * np.arccos(d)


def test_full_pipeline_zero_noise_exact_tracking():
    rng = np.random.default_rng(123)

    dt = 0.01
    n_steps = 2000  # 20 s at 100 Hz gyro rate
    mag_sun_period = 10  # updates at 10 Hz

    q0_true = quat_normalize(rng.normal(size=4))
    omega_true = np.array([0.05, -0.03, 0.02])

    true_traj = propagate(q0_true, lambda t: omega_true, dt, n_steps)

    r_pos = nominal_leo_position_km(altitude_km=550.0, lat_deg=10.0, lon_deg=30.0)
    B_inertial = field_dipole(r_pos)
    sun_inertial = np.array([1.0, 0.0, 0.0])

    gyro = GyroModel(arw_deg_per_sqrt_hr=0.0, bias_instability_deg_per_hr=0.0,
                      bias0=[0, 0, 0], rng=rng)
    mag = MagnetometerModel(noise_std_nT=0.0, rng=rng)
    sun = SunSensorModel(accuracy_deg=0.0, rng=rng)

    A0_true = quat_to_dcm(true_traj[0])
    b1_0 = sun.sample(sun_inertial, A0_true)
    b2_0 = mag.sample(B_inertial, A0_true)

    P0 = np.diag([1e-8] * 3 + [1e-12] * 3)
    ukf = MultiplicativeUKF.from_triad(sun_inertial, B_inertial, b1_0, b2_0,
                                        bias0=[0, 0, 0], P0=P0)

    # Initialization should already be (numerically) exact.
    assert _quat_angle_error_rad(ukf.q, true_traj[0]) < 1e-9

    Q = np.diag([1e-10] * 3 + [1e-14] * 3)
    R_mag = np.diag([0.7 ** 2] * 3)
    R_sun = np.diag([np.deg2rad(0.5) ** 2] * 3)

    max_angle_err = 0.0
    max_bias_err = 0.0

    for k in range(1, n_steps + 1):
        omega_meas = gyro.sample(omega_true, dt)
        ukf.predict(omega_meas, dt, Q)

        A_true_k = quat_to_dcm(true_traj[k])

        if k % mag_sun_period == 0:
            b_mag = mag.sample(B_inertial, A_true_k)
            ukf.update_vector(b_mag, B_inertial, R_mag)
            b_sun = sun.sample(sun_inertial, A_true_k)
            ukf.update_vector(b_sun, sun_inertial, R_sun)

        angle_err = _quat_angle_error_rad(ukf.q, true_traj[k])
        bias_err = np.linalg.norm(ukf.bias)
        max_angle_err = max(max_angle_err, angle_err)
        max_bias_err = max(max_bias_err, bias_err)

    assert max_angle_err < 1e-6, f"max attitude error {max_angle_err} rad exceeds tolerance"
    assert max_bias_err < 1e-8, f"max bias error {max_bias_err} rad/s exceeds tolerance"
