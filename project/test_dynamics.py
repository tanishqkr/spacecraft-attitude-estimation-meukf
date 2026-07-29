import numpy as np

from dynamics import (
    propagate,
    quat_normalize,
    quat_to_dcm,
    dcm_to_quat,
    quat_multiply,
    rk4_step,
)


def test_quaternion_norm_stays_unit_over_long_zero_noise_run():
    rng = np.random.default_rng(0)
    q0 = quat_normalize(rng.normal(size=4))
    omega_const = np.array([0.05, -0.03, 0.02])  # rad/s, constant body rate

    dt = 0.01
    n_steps = 200_000  # thousands of steps, well beyond required minimum
    traj = propagate(q0, lambda t: omega_const, dt, n_steps)

    norms = np.linalg.norm(traj, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-10)


def test_quaternion_norm_drifts_without_renormalization_but_rk4_is_still_accurate():
    # Sanity check that RK4 without renormalization is still very close to
    # unit norm over a shorter run (RK4 itself is accurate; renormalization
    # is defensive per the guide, not a crutch for a bad integrator).
    rng = np.random.default_rng(1)
    q0 = quat_normalize(rng.normal(size=4))
    omega_const = np.array([0.1, 0.1, 0.1])
    dt = 0.01
    n_steps = 1000
    traj = propagate(q0, lambda t: omega_const, dt, n_steps, renormalize=False)
    norms = np.linalg.norm(traj, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_constant_z_rotation_matches_analytic_solution():
    # Rotation about body z-axis at rate w: analytic quaternion is
    # q(t) = [0, 0, sin(w t / 2), cos(w t / 2)].
    w = 0.3  # rad/s
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    dt = 0.001
    n_steps = 5000
    traj = propagate(q0, lambda t: np.array([0.0, 0.0, w]), dt, n_steps)

    t_final = n_steps * dt
    q_expected = np.array([0.0, 0.0, np.sin(w * t_final / 2.0), np.cos(w * t_final / 2.0)])
    q_final = traj[-1]
    if np.dot(q_final, q_expected) < 0:
        q_final = -q_final
    assert np.allclose(q_final, q_expected, atol=1e-8)


def test_quat_to_dcm_is_orthonormal_and_proper():
    rng = np.random.default_rng(2)
    q = quat_normalize(rng.normal(size=4))
    A = quat_to_dcm(q)
    assert np.allclose(A @ A.T, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(A), 1.0, atol=1e-10)


def test_dcm_quat_roundtrip():
    rng = np.random.default_rng(3)
    for _ in range(20):
        q = quat_normalize(rng.normal(size=4))
        if q[3] < 0:
            q = -q
        A = quat_to_dcm(q)
        q_rt = dcm_to_quat(A)
        assert np.allclose(q_rt, q, atol=1e-9)


def test_quat_multiply_matches_dcm_composition():
    rng = np.random.default_rng(4)
    p = quat_normalize(rng.normal(size=4))
    q = quat_normalize(rng.normal(size=4))
    pq = quat_multiply(p, q)
    A_pq = quat_to_dcm(pq)
    A_p = quat_to_dcm(p)
    A_q = quat_to_dcm(q)
    assert np.allclose(A_pq, A_q @ A_p, atol=1e-10)
