"""Rigid-body quaternion kinematics with RK4 integration.

Quaternion convention: scalar-last, q = [q1, q2, q3, q4] with q4 the scalar
part (Markley & Crassidis / JPL convention). The quaternion represents the
attitude of the body frame relative to the inertial frame such that a vector
known in the inertial frame maps to the body frame via v_B = A(q) @ v_I.
"""
import numpy as np


def skew(v):
    """3x3 skew-symmetric cross-product matrix of a 3-vector."""
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def quat_normalize(q):
    """Return q normalized to unit norm."""
    return np.asarray(q) / np.linalg.norm(q)


def quat_to_dcm(q):
    """Attitude matrix A(q): rotates an inertial-frame vector into the body
    frame, v_B = A(q) @ v_I."""
    q = np.asarray(q, dtype=float)
    qv = q[:3]
    q4 = q[3]
    return (q4 ** 2 - qv @ qv) * np.eye(3) + 2.0 * np.outer(qv, qv) - 2.0 * q4 * skew(qv)


def dcm_to_quat(A):
    """Shepperd's method: robust DCM -> quaternion (scalar-last) conversion.

    A is the attitude matrix such that v_B = A @ v_I (same convention as
    quat_to_dcm). Returns a quaternion with q4 >= 0 (canonical sign).
    """
    A = np.asarray(A, dtype=float)
    tr = np.trace(A)
    candidates = np.array([A[0, 0], A[1, 1], A[2, 2], tr])
    i = int(np.argmax(candidates))

    q = np.zeros(4)
    if i == 3:
        q4 = 0.5 * np.sqrt(1.0 + tr)
        q[3] = q4
        q[0] = (A[1, 2] - A[2, 1]) / (4.0 * q4)
        q[1] = (A[2, 0] - A[0, 2]) / (4.0 * q4)
        q[2] = (A[0, 1] - A[1, 0]) / (4.0 * q4)
    elif i == 0:
        qx = 0.5 * np.sqrt(1.0 + 2.0 * A[0, 0] - tr)
        q[0] = qx
        q[1] = (A[0, 1] + A[1, 0]) / (4.0 * qx)
        q[2] = (A[0, 2] + A[2, 0]) / (4.0 * qx)
        q[3] = (A[1, 2] - A[2, 1]) / (4.0 * qx)
    elif i == 1:
        qy = 0.5 * np.sqrt(1.0 + 2.0 * A[1, 1] - tr)
        q[1] = qy
        q[0] = (A[0, 1] + A[1, 0]) / (4.0 * qy)
        q[2] = (A[1, 2] + A[2, 1]) / (4.0 * qy)
        q[3] = (A[2, 0] - A[0, 2]) / (4.0 * qy)
    else:
        qz = 0.5 * np.sqrt(1.0 + 2.0 * A[2, 2] - tr)
        q[2] = qz
        q[0] = (A[0, 2] + A[2, 0]) / (4.0 * qz)
        q[1] = (A[1, 2] + A[2, 1]) / (4.0 * qz)
        q[3] = (A[0, 1] - A[1, 0]) / (4.0 * qz)

    q = quat_normalize(q)
    if q[3] < 0.0:
        q = -q
    return q


def quat_multiply(p, q):
    """Hamilton product p (x) q for scalar-last quaternions, representing
    the composition of the rotation p followed by the rotation q (i.e. the
    attitude matrix of the product is A(q) @ A(p))."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    pv, p4 = p[:3], p[3]
    qv, q4 = q[:3], q[3]
    v = p4 * qv + q4 * pv + np.cross(pv, qv)
    s = p4 * q4 - pv @ qv
    return np.array([v[0], v[1], v[2], s])


def quat_kinematics(q, omega):
    """dq/dt = 1/2 * Xi(q) @ omega, equivalent to 1/2 * Omega(omega) @ q."""
    q = np.asarray(q, dtype=float)
    qv, q4 = q[:3], q[3]
    Xi = np.zeros((4, 3))
    Xi[:3, :] = q4 * np.eye(3) + skew(qv)
    Xi[3, :] = -qv
    return 0.5 * Xi @ np.asarray(omega, dtype=float)


def rk4_step(q, omega, dt, renormalize=True):
    """One fixed-step RK4 integration step of the quaternion kinematics.

    `omega` is the (assumed constant over the step) body angular velocity.
    """
    k1 = quat_kinematics(q, omega)
    k2 = quat_kinematics(q + 0.5 * dt * k1, omega)
    k3 = quat_kinematics(q + 0.5 * dt * k2, omega)
    k4 = quat_kinematics(q + dt * k3, omega)
    q_next = q + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    if renormalize:
        q_next = quat_normalize(q_next)
    return q_next


def propagate(q0, omega_func, dt, n_steps, renormalize=True):
    """Propagate quaternion kinematics for n_steps of size dt.

    omega_func(t) -> body angular velocity (3,) at time t (evaluated at the
    start of each step; treated as constant over the step, consistent with a
    fixed-step gyro-driven predict loop).

    Returns array of shape (n_steps + 1, 4) including the initial state.
    """
    q = quat_normalize(np.asarray(q0, dtype=float))
    traj = np.zeros((n_steps + 1, 4))
    traj[0] = q
    t = 0.0
    for k in range(n_steps):
        omega = omega_func(t)
        q = rk4_step(q, omega, dt, renormalize=renormalize)
        traj[k + 1] = q
        t += dt
    return traj
