"""Datasheet-grounded sensor models: gyroscope, magnetometer, sun-sensor-
equivalent. Noise/bias numbers come from Section 2 of the implementation
guide:

  Gyroscope (AAC Clyde Space PG400): ARW 0.23 deg/sqrt(hr);
      bias instability 1 deg/hr.
  Magnetometer (LEMI-011B fluxgate): 0.7 nT rms noise at 12.83 Hz.
  Sun sensor (CubeSatShop NSS): +/-0.5 deg accuracy.

Modeling assumptions (documented here since the datasheets don't specify a
simulation-ready random-process form):
  - Gyro bias instability is treated as driving a random-walk bias process
    whose 1-hour standard deviation equals the datasheet bias-instability
    figure (a simplification of the true Allan-variance flicker-noise
    floor, adequate for a coarse-sensor-class simulation study).
  - The magnetometer's 0.7 nT rms figure (measured at 12.83 Hz) is applied
    as the per-sample noise std of each body-frame field component at
    whatever discrete update rate the simulation uses, since it is reported
    as an rms noise level rather than a spectral density.
  - The sun sensor's +/-0.5 deg accuracy is treated as a 1-sigma angular
    error of the measured sun-direction unit vector about a random axis
    perpendicular to the true direction (small-angle approximation).
"""
import numpy as np

DEG2RAD = np.pi / 180.0


class GyroModel:
    def __init__(self, arw_deg_per_sqrt_hr=0.23, bias_instability_deg_per_hr=1.0,
                 bias0=None, rng=None):
        self.arw_rad_per_sqrt_s = arw_deg_per_sqrt_hr * DEG2RAD / np.sqrt(3600.0)
        bi_rad_per_s = bias_instability_deg_per_hr * DEG2RAD / 3600.0
        self.sigma_rw = bi_rad_per_s / np.sqrt(3600.0)  # rad/s per sqrt(s)
        self.bias = np.zeros(3) if bias0 is None else np.array(bias0, dtype=float)
        self.rng = rng if rng is not None else np.random.default_rng()

    def sample(self, omega_true_body, dt):
        """Return a noisy gyro measurement and advance the internal bias
        random walk by one step of size dt."""
        self.bias = self.bias + self.rng.normal(0.0, self.sigma_rw * np.sqrt(dt), size=3)
        white_noise_std = self.arw_rad_per_sqrt_s / np.sqrt(dt)
        noise = self.rng.normal(0.0, white_noise_std, size=3)
        return np.asarray(omega_true_body, dtype=float) + self.bias + noise


class MagnetometerModel:
    def __init__(self, noise_std_nT=0.7, rng=None):
        self.noise_std_nT = noise_std_nT
        self.rng = rng if rng is not None else np.random.default_rng()

    def sample(self, B_true_inertial_nT, attitude_dcm):
        """Rotate the true inertial-frame field into the body frame via the
        true attitude and add measurement noise."""
        B_body_true = attitude_dcm @ np.asarray(B_true_inertial_nT, dtype=float)
        noise = self.rng.normal(0.0, self.noise_std_nT, size=3)
        return B_body_true + noise


class SunSensorModel:
    def __init__(self, accuracy_deg=0.5, rng=None):
        self.sigma_rad = accuracy_deg * DEG2RAD
        self.rng = rng if rng is not None else np.random.default_rng()

    def sample(self, sun_true_inertial_unit, attitude_dcm):
        """Rotate the true Sun-direction unit vector into the body frame
        and add small-angle angular noise about a random perpendicular
        axis."""
        s_true = attitude_dcm @ np.asarray(sun_true_inertial_unit, dtype=float)
        s_true = s_true / np.linalg.norm(s_true)

        if self.sigma_rad == 0.0:
            return s_true

        # Build a random axis perpendicular to s_true.
        arbitrary = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(arbitrary, s_true)) > 0.9:
            arbitrary = np.array([0.0, 1.0, 0.0])
        perp1 = np.cross(s_true, arbitrary)
        perp1 /= np.linalg.norm(perp1)
        perp2 = np.cross(s_true, perp1)

        theta = self.rng.uniform(0.0, 2.0 * np.pi)
        axis = np.cos(theta) * perp1 + np.sin(theta) * perp2

        angle = self.rng.normal(0.0, self.sigma_rad)
        # Rodrigues' rotation formula, small-angle noise rotation of s_true
        # about `axis`.
        s_noisy = (s_true * np.cos(angle)
                   + np.cross(axis, s_true) * np.sin(angle)
                   + axis * np.dot(axis, s_true) * (1.0 - np.cos(angle)))
        return s_noisy / np.linalg.norm(s_noisy)
