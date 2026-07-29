import numpy as np

from dynamics import quat_normalize, quat_to_dcm
from triad import triad_quat, triad_dcm


def _random_unit_vector(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def test_triad_recovers_exact_attitude_from_noiseless_vectors():
    rng = np.random.default_rng(42)

    for _ in range(50):
        q_true = quat_normalize(rng.normal(size=4))
        if q_true[3] < 0:
            q_true = -q_true
        A_true = quat_to_dcm(q_true)

        r1 = _random_unit_vector(rng)
        r2 = _random_unit_vector(rng)
        # Guard against near-parallel reference vectors, which make TRIAD
        # ill-conditioned regardless of correctness.
        while abs(np.dot(r1, r2)) > 0.99:
            r2 = _random_unit_vector(rng)

        b1 = A_true @ r1
        b2 = A_true @ r2

        q_est = triad_quat(r1, r2, b1, b2)
        if np.dot(q_est, q_true) < 0:
            q_est = -q_est

        assert np.allclose(q_est, q_true, atol=1e-9)


def test_triad_dcm_recovers_exact_attitude_matrix():
    rng = np.random.default_rng(7)
    q_true = quat_normalize(rng.normal(size=4))
    A_true = quat_to_dcm(q_true)

    r1 = np.array([1.0, 0.0, 0.0])
    r2 = np.array([0.0, 1.0, 0.0])
    b1 = A_true @ r1
    b2 = A_true @ r2

    A_est = triad_dcm(r1, r2, b1, b2)
    assert np.allclose(A_est, A_true, atol=1e-9)


def test_triad_matches_sun_mag_classical_use_case():
    # Sun direction (primary, accurate) + magnetic field direction
    # (secondary, noisier) -- the classical coarse sun-mag TRIAD case.
    rng = np.random.default_rng(11)
    q_true = quat_normalize(rng.normal(size=4))
    A_true = quat_to_dcm(q_true)

    sun_inertial = np.array([1.0, 0.0, 0.0])
    mag_inertial = np.array([0.3, 0.1, 0.95])
    mag_inertial /= np.linalg.norm(mag_inertial)

    sun_body = A_true @ sun_inertial
    mag_body = A_true @ mag_inertial

    q_est = triad_quat(sun_inertial, mag_inertial, sun_body, mag_body)
    if np.dot(q_est, q_true) < 0:
        q_est = -q_est
    assert np.allclose(q_est, q_true, atol=1e-9)
