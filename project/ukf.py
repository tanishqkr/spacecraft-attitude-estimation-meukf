"""Multiplicative-error Unscented Kalman Filter for attitude + gyro bias.

Follows Crassidis & Markley, "Unscented Filtering for Spacecraft Attitude
Estimation," JGCD 26(4), 2003: the global state is a reference quaternion
(carried separately, never perturbed additively) plus a gyro bias; the
filter's local error state is 6-dimensional -- a 3-parameter generalized
Rodrigues parameter (GRP) attitude error and a 3-parameter bias error.
Sigma points are drawn in this local error space, mapped to full
quaternions via the GRP -> error-quaternion map and multiplicative
composition with the reference quaternion, propagated/measured, and then
the local error is reset to zero by folding the estimated correction back
into the reference quaternion and bias (the defining behavior of a
multiplicative filter; see guide Gap #1).
"""
import numpy as np

from dynamics import quat_normalize, quat_multiply, quat_to_dcm, rk4_step
from triad import triad_quat

# GRP parameters (Crassidis & Markley default choice).
GRP_A = 1.0
GRP_F = 2.0 * (GRP_A + 1.0)


def grp_from_error_quat(dq):
    """Map an error quaternion (scalar-last) to its 3-parameter GRP."""
    dq = np.asarray(dq, dtype=float)
    dqv, dq4 = dq[:3], dq[3]
    return GRP_F * dqv / (GRP_A + dq4)


def error_quat_from_grp(dp):
    """Inverse GRP map: 3-parameter GRP -> unit error quaternion
    (scalar-last), choosing the root with dq4 >= -a (short-rotation
    branch)."""
    dp = np.asarray(dp, dtype=float)
    p2 = dp @ dp
    dq4 = (-GRP_A * p2 + GRP_F * np.sqrt(GRP_F ** 2 + (1.0 - GRP_A ** 2) * p2)) / (GRP_F ** 2 + p2)
    dqv = (1.0 / GRP_F) * (GRP_A + dq4) * dp
    dq = np.array([dqv[0], dqv[1], dqv[2], dq4])
    return quat_normalize(dq)


def _symmetrize_and_jitter_cholesky(P, jitter0=1e-12, max_tries=8):
    """Cholesky of a symmetrized, jitter-regularized covariance. Raises if
    positive-definiteness cannot be recovered within max_tries -- this must
    never silently fail (guide Section 7 checklist)."""
    Psym = 0.5 * (P + P.T)
    jitter = jitter0
    for _ in range(max_tries):
        try:
            return np.linalg.cholesky(Psym + jitter * np.eye(P.shape[0]))
        except np.linalg.LinAlgError:
            jitter *= 10.0
    raise np.linalg.LinAlgError(
        f"Cholesky failed to converge after regularizing with jitter up to {jitter:.3e}"
    )


class SigmaPointSpec:
    """Van der Merwe scaled sigma-point weights for an n-dimensional local
    error state."""

    def __init__(self, n, alpha=1e-1, beta=2.0, kappa=0.0):
        self.n = n
        self.lam = alpha ** 2 * (n + kappa) - n
        self.gamma = np.sqrt(n + self.lam)
        self.Wm = np.full(2 * n + 1, 1.0 / (2.0 * (n + self.lam)))
        self.Wc = self.Wm.copy()
        self.Wm[0] = self.lam / (n + self.lam)
        self.Wc[0] = self.lam / (n + self.lam) + (1.0 - alpha ** 2 + beta)


class MultiplicativeUKF:
    """7-state global attitude (quaternion) + bias filter with a 6-D local
    error state [attitude GRP error (3); bias error (3)]."""

    def __init__(self, q0, bias0, P0, sigma_spec=None):
        self.q = quat_normalize(np.asarray(q0, dtype=float))
        self.bias = np.array(bias0, dtype=float)
        self.P = np.array(P0, dtype=float)
        self.n = 6
        self.spec = sigma_spec if sigma_spec is not None else SigmaPointSpec(self.n)

    @classmethod
    def from_triad(cls, r1, r2, b1, b2, bias0, P0, sigma_spec=None):
        """Initialize the filter's starting attitude from the TRIAD
        baseline computed from the first available vector measurement
        pair, per guide Phase 3 item 16 (Gap #2, second self-review pass)."""
        q0 = triad_quat(r1, r2, b1, b2)
        return cls(q0, bias0, P0, sigma_spec=sigma_spec)

    def _local_sigma_points(self):
        S = _symmetrize_and_jitter_cholesky(self.P)
        pts = np.zeros((2 * self.n + 1, self.n))
        pts[0] = 0.0
        for i in range(self.n):
            col = self.spec.gamma * S[:, i]
            pts[1 + i] = col
            pts[1 + self.n + i] = -col
        return pts

    def _expand_sigma_point(self, dx):
        """Local error vector (6,) -> (quaternion, bias) full-state sigma
        point, composed multiplicatively about the current reference."""
        dp = dx[:3]
        dq = error_quat_from_grp(dp)
        # q_i = dq (x) q_ref in the standard multiplicative-error sense,
        # i.e. A(q_i) = A(dq) @ A(self.q); quat_multiply's semantics give
        # that via quat_multiply(self.q, dq).
        q_i = quat_multiply(self.q, dq)
        q_i = quat_normalize(q_i)
        b_i = self.bias + dx[3:]
        return q_i, b_i

    def predict(self, gyro_meas, dt, Q):
        """Propagate the filter one step using a gyro measurement (rad/s)
        assumed constant over dt. Q is the 6x6 process noise covariance
        added to the predicted local-error covariance."""
        local_pts = self._local_sigma_points()
        n_sig = local_pts.shape[0]

        q_sigmas = np.zeros((n_sig, 4))
        b_sigmas = np.zeros((n_sig, 3))
        for i in range(n_sig):
            q_i, b_i = self._expand_sigma_point(local_pts[i])
            omega_i = gyro_meas - b_i
            q_sigmas[i] = rk4_step(q_i, omega_i, dt)
            b_sigmas[i] = b_i  # bias: random walk, mean unchanged by dynamics

        # New reference = propagated "central" sigma point (index 0).
        q_ref_new = quat_normalize(q_sigmas[0])
        b_ref_new = b_sigmas[0]

        # Re-express every propagated sigma point as a local error relative
        # to the new reference, to accumulate the predicted covariance.
        dx_pts = np.zeros((n_sig, self.n))
        for i in range(n_sig):
            # Error quaternion of q_sigmas[i] relative to q_ref_new: dq such
            # that q_sigmas[i] = dq (x) q_ref_new, i.e.
            # A(q_sigmas[i]) = A(dq) @ A(q_ref_new). Solving with
            # quat_multiply's semantics: dq = quat_multiply(q_ref_inv, q_sigmas[i]).
            q_ref_inv = q_ref_new * np.array([-1.0, -1.0, -1.0, 1.0])
            dq = quat_multiply(q_ref_inv, q_sigmas[i])
            dq = quat_normalize(dq)
            if dq[3] < 0.0:
                dq = -dq
            dp = grp_from_error_quat(dq)
            dx_pts[i, :3] = dp
            dx_pts[i, 3:] = b_sigmas[i] - b_ref_new

        dx_mean = np.sum(self.spec.Wm[:, None] * dx_pts, axis=0)
        P_bar = np.zeros((self.n, self.n))
        for i in range(n_sig):
            d = (dx_pts[i] - dx_mean)[:, None]
            P_bar += self.spec.Wc[i] * (d @ d.T)
        P_bar += Q

        self.q = q_ref_new
        self.bias = b_ref_new + dx_mean[3:]
        self.P = P_bar

    def _measurement_sigma_predict(self, r_ref_inertial):
        """Sigma-point measurement prediction for a vector sensor, without
        folding in measurement noise R yet. Returns the local sigma points
        (needed for the cross-covariance), the predicted mean measurement,
        the sigma-point spread of Pyy (R excluded), and Pxy."""
        local_pts = self._local_sigma_points()
        n_sig = local_pts.shape[0]

        y_sigmas = np.zeros((n_sig, 3))
        for i in range(n_sig):
            q_i, _ = self._expand_sigma_point(local_pts[i])
            y_sigmas[i] = quat_to_dcm(q_i) @ np.asarray(r_ref_inertial, dtype=float)

        y_bar = np.sum(self.spec.Wm[:, None] * y_sigmas, axis=0)

        Pyy_spread = np.zeros((3, 3))
        Pxy = np.zeros((self.n, 3))
        for i in range(n_sig):
            dy = (y_sigmas[i] - y_bar)[:, None]
            Pyy_spread += self.spec.Wc[i] * (dy @ dy.T)
            Pxy += self.spec.Wc[i] * (local_pts[i][:, None] @ dy.T)

        return y_bar, Pyy_spread, Pxy

    def _apply_correction(self, innovation, Pyy, Pxy):
        """Compute the Kalman gain from a finalized Pyy (spread + R, or
        spread + inflated R) and fold the correction into the reference
        quaternion/bias multiplicatively, resetting the local error mean to
        zero (guide Gap #1)."""
        K = Pxy @ np.linalg.inv(Pyy)
        dx_est = K @ innovation

        dp_est = dx_est[:3]
        db_est = dx_est[3:]
        dq_est = error_quat_from_grp(dp_est)

        self.q = quat_normalize(quat_multiply(self.q, dq_est))
        self.bias = self.bias + db_est
        self.P = self.P - K @ Pyy @ K.T

    def update_vector(self, y_meas, r_ref_inertial, R):
        """Measurement update from a unit/known-magnitude vector sensor
        (magnetometer or sun-sensor-equivalent). r_ref_inertial is the known
        true reference vector in the inertial frame; y_meas is the noisy
        body-frame observation. R is the measurement noise covariance."""
        y_bar, Pyy_spread, Pxy = self._measurement_sigma_predict(r_ref_inertial)
        innovation = np.asarray(y_meas, dtype=float) - y_bar
        Pyy = Pyy_spread + np.array(R, dtype=float)
        self._apply_correction(innovation, Pyy, Pxy)
        return innovation, Pyy

    def update_vector_adaptive(self, y_meas, r_ref_inertial, R, detector):
        """Measurement update with chi-square innovation monitoring and
        adaptive covariance inflation (guide Phase 6): the fault statistic
        is computed against the *nominal* R before any correction is
        applied; if it exceeds the detector's threshold, R is inflated for
        this update so the anomalous measurement is down-weighted rather
        than hard-rejected."""
        y_bar, Pyy_spread, Pxy = self._measurement_sigma_predict(r_ref_inertial)
        innovation = np.asarray(y_meas, dtype=float) - y_bar
        R = np.array(R, dtype=float)

        Pyy_nominal = Pyy_spread + R
        detected, stat = detector.test(innovation, Pyy_nominal)

        R_used = R * detector.inflation_factor if detected else R
        Pyy = Pyy_spread + R_used
        self._apply_correction(innovation, Pyy, Pxy)

        return innovation, Pyy, detected, stat
