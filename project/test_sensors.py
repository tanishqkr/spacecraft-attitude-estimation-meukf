import numpy as np

from dynamics import quat_normalize, quat_to_dcm
from earth_field import field_dipole, nominal_leo_position_km, dipole_axis
from sensors import GyroModel, MagnetometerModel, SunSensorModel


def test_dipole_field_at_equator_perpendicular_to_axis_points_opposite_dipole():
    # Classic dipole-field identity: on the equatorial plane of the dipole
    # (m_hat . r_hat = 0), B = -B0 * (Re/r)^3 * m_hat.
    m_hat = dipole_axis(tilt_deg=0.0, lon_deg=0.0)  # axis along +z
    r_eci = np.array([7000.0, 0.0, 0.0])  # perpendicular to m_hat
    B = field_dipole(r_eci, tilt_deg=0.0, lon_deg=0.0)
    from earth_field import RE_KM, B0_NT
    expected_mag = B0_NT * (RE_KM / np.linalg.norm(r_eci)) ** 3
    assert np.allclose(B, -expected_mag * m_hat, atol=1e-6)


def test_dipole_field_falls_off_as_inverse_cube():
    r1 = nominal_leo_position_km(altitude_km=550.0, lat_deg=20.0, lon_deg=10.0)
    r2 = r1 * 2.0
    B1 = field_dipole(r1)
    B2 = field_dipole(r2)
    assert np.isclose(np.linalg.norm(B1) / np.linalg.norm(B2), 8.0, rtol=1e-9)


def test_gyro_zero_noise_reproduces_true_rate_exactly():
    gyro = GyroModel(arw_deg_per_sqrt_hr=0.0, bias_instability_deg_per_hr=0.0, bias0=[0, 0, 0])
    omega_true = np.array([0.01, -0.02, 0.03])
    for _ in range(100):
        meas = gyro.sample(omega_true, dt=0.01)
        assert np.allclose(meas, omega_true, atol=1e-15)


def test_gyro_noisy_output_has_expected_statistics():
    rng = np.random.default_rng(0)
    gyro = GyroModel(arw_deg_per_sqrt_hr=0.23, bias_instability_deg_per_hr=1.0,
                      bias0=[0, 0, 0], rng=rng)
    omega_true = np.zeros(3)
    dt = 0.01
    n = 20000
    samples = np.array([gyro.sample(omega_true, dt) for _ in range(n)])
    # White-noise term dominates at this dt; std should be close to
    # arw / sqrt(dt) (bias random walk drift is comparatively tiny).
    expected_std = gyro.arw_rad_per_sqrt_s / np.sqrt(dt)
    empirical_std = samples.std(axis=0)
    assert np.allclose(empirical_std, expected_std, rtol=0.1)


def test_magnetometer_zero_noise_reproduces_true_rotated_field():
    rng = np.random.default_rng(1)
    q = quat_normalize(rng.normal(size=4))
    A = quat_to_dcm(q)
    B_true_inertial = np.array([12000.0, -5000.0, 30000.0])  # nT

    mag = MagnetometerModel(noise_std_nT=0.0)
    meas = mag.sample(B_true_inertial, A)
    assert np.allclose(meas, A @ B_true_inertial, atol=1e-9)


def test_magnetometer_noise_std_matches_datasheet():
    rng = np.random.default_rng(2)
    mag = MagnetometerModel(noise_std_nT=0.7, rng=rng)
    A = np.eye(3)
    B_true = np.array([20000.0, 0.0, 0.0])
    samples = np.array([mag.sample(B_true, A) for _ in range(20000)])
    residuals = samples - B_true
    assert np.allclose(residuals.std(axis=0), 0.7, rtol=0.1)


def test_sun_sensor_zero_noise_reproduces_true_rotated_direction():
    rng = np.random.default_rng(3)
    q = quat_normalize(rng.normal(size=4))
    A = quat_to_dcm(q)
    sun_inertial = np.array([1.0, 0.0, 0.0])

    sensor = SunSensorModel(accuracy_deg=0.0)
    meas = sensor.sample(sun_inertial, A)
    assert np.allclose(meas, A @ sun_inertial, atol=1e-12)
    assert np.isclose(np.linalg.norm(meas), 1.0, atol=1e-12)


def test_sun_sensor_noise_angle_matches_accuracy_spec():
    rng = np.random.default_rng(4)
    sensor = SunSensorModel(accuracy_deg=0.5, rng=rng)
    A = np.eye(3)
    sun_inertial = np.array([0.0, 0.0, 1.0])

    angles_deg = []
    for _ in range(20000):
        meas = sensor.sample(sun_inertial, A)
        cos_angle = np.clip(np.dot(meas, sun_inertial), -1.0, 1.0)
        angles_deg.append(np.degrees(np.arccos(cos_angle)))
    angles_deg = np.array(angles_deg)
    # The reported angular deviation is the magnitude of a zero-mean normal
    # rotation angle (half-normal distributed), so its RMS -- not its std --
    # recovers the underlying sigma regardless of the folding at zero.
    rms_deg = np.sqrt(np.mean(angles_deg ** 2))
    assert np.isclose(rms_deg, 0.5, rtol=0.1)
