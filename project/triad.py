"""TRIAD algorithm: deterministic attitude from two reference/observation
vector pairs. Used both as a coarse baseline and for UKF initialization.
"""
import numpy as np

from dynamics import dcm_to_quat


def _triad_frame(v1, v2):
    """Build an orthonormal triad from a primary vector v1 (trusted more
    precisely) and a secondary vector v2."""
    t1 = v1 / np.linalg.norm(v1)
    t2 = np.cross(v1, v2)
    t2 = t2 / np.linalg.norm(t2)
    t3 = np.cross(t1, t2)
    return np.column_stack([t1, t2, t3])


def triad_dcm(r1, r2, b1, b2):
    """Compute the attitude matrix A such that v_B = A @ v_I, given two
    reference vectors (r1, r2) known in the inertial frame and the matching
    body-frame observations (b1, b2). r1/b1 is the primary (more accurate)
    pair, e.g. Sun direction; r2/b2 the secondary, e.g. magnetic field."""
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)
    b1 = np.asarray(b1, dtype=float)
    b2 = np.asarray(b2, dtype=float)

    R_ref = _triad_frame(r1, r2)
    R_body = _triad_frame(b1, b2)
    A = R_body @ R_ref.T
    return A


def triad_quat(r1, r2, b1, b2):
    """TRIAD attitude estimate as a scalar-last quaternion."""
    A = triad_dcm(r1, r2, b1, b2)
    return dcm_to_quat(A)
