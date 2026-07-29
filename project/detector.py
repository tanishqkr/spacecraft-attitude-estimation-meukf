"""Chi-square innovation-based fault detection with adaptive covariance
inflation (guide Phase 6).

Threshold grounding: Fault-Tolerant Spacecraft Attitude Determination
using State Estimation Techniques, arXiv:2506.21016 (June 2025), uses a
chi-square test on the innovation with a per-sensor isolation threshold of
chi^2_{3, 0.95} for 3-dimensional measurements -- exactly matching this
project's 3-component magnetometer and sun-sensor vector measurements, so
that threshold is used directly here (see faults.py for the full source
citation).
"""
import numpy as np
from scipy.stats import chi2


class ChiSquareDetector:
    def __init__(self, dof=3, confidence=0.95, inflation_factor=10.0):
        self.dof = dof
        self.confidence = confidence
        self.threshold = chi2.ppf(confidence, dof)
        self.inflation_factor = inflation_factor

    def test(self, innovation, Pyy):
        """Normalized innovation squared (NIS) statistic against the
        chi-square threshold. Returns (fault_detected: bool, statistic: float)."""
        innovation = np.asarray(innovation, dtype=float)
        stat = float(innovation @ np.linalg.inv(Pyy) @ innovation)
        return stat > self.threshold, stat
