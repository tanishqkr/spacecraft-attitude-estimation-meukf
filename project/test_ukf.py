import numpy as np
import pytest

from dynamics import quat_normalize
from ukf import (
    grp_from_error_quat,
    error_quat_from_grp,
    _symmetrize_and_jitter_cholesky,
    MultiplicativeUKF,
)


def test_grp_roundtrip_small_and_large_errors():
    rng = np.random.default_rng(0)
    for scale in (1e-4, 1e-2, 0.5, 1.5):
        for _ in range(20):
            dp = rng.normal(size=3) * scale
            dq = error_quat_from_grp(dp)
            assert np.isclose(np.linalg.norm(dq), 1.0, atol=1e-10)
            dp_rt = grp_from_error_quat(dq)
            assert np.allclose(dp_rt, dp, atol=1e-8)


def test_grp_zero_error_maps_to_identity_quaternion():
    dq = error_quat_from_grp(np.zeros(3))
    assert np.allclose(dq, np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-12)


def test_cholesky_symmetrize_and_jitter_recovers_from_asymmetry_and_near_singularity():
    # Slightly asymmetric due to floating point, and nearly singular.
    P = np.diag([1e-10, 1e-10, 1e-10, 1.0, 1.0, 1.0])
    P[0, 1] += 1e-18  # tiny asymmetry
    S = _symmetrize_and_jitter_cholesky(P)
    reconstructed = S @ S.T
    assert np.allclose(reconstructed, 0.5 * (P + P.T), atol=1e-6)


def test_cholesky_raises_cleanly_on_indefinite_matrix_it_cannot_fix():
    P = np.diag([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0])  # deeply indefinite
    with pytest.raises(np.linalg.LinAlgError):
        _symmetrize_and_jitter_cholesky(P, jitter0=1e-12, max_tries=3)


def test_sigma_points_recover_mean_and_covariance():
    rng = np.random.default_rng(1)
    q0 = quat_normalize(rng.normal(size=4))
    bias0 = np.zeros(3)
    P0 = np.diag([1e-4] * 3 + [1e-8] * 3)
    ukf = MultiplicativeUKF(q0, bias0, P0)

    pts = ukf._local_sigma_points()
    mean = np.sum(ukf.spec.Wm[:, None] * pts, axis=0)
    cov = np.zeros((6, 6))
    for i in range(pts.shape[0]):
        d = (pts[i] - mean)[:, None]
        cov += ukf.spec.Wc[i] * (d @ d.T)
    assert np.allclose(mean, 0.0, atol=1e-12)
    assert np.allclose(cov, P0, atol=1e-9)


def test_predict_preserves_quaternion_unit_norm():
    rng = np.random.default_rng(2)
    q0 = quat_normalize(rng.normal(size=4))
    bias0 = np.array([1e-5, -2e-5, 3e-5])
    P0 = np.diag([1e-6] * 3 + [1e-10] * 3)
    ukf = MultiplicativeUKF(q0, bias0, P0)

    gyro = np.array([0.01, -0.02, 0.005])
    Q = np.diag([1e-8] * 3 + [1e-12] * 3)
    for _ in range(50):
        ukf.predict(gyro, dt=0.01, Q=Q)
        assert np.isclose(np.linalg.norm(ukf.q), 1.0, atol=1e-10)
        assert np.all(np.linalg.eigvalsh(0.5 * (ukf.P + ukf.P.T)) > -1e-12)
