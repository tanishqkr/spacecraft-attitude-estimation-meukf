"""Phase 7: Monte Carlo evaluation harness.

Fixes one trajectory and fault scenario (a magnetometer bias jump injected
partway through the run) and repeats it over many independent noise seeds,
recording steady-state attitude error (UKF vs. the TRIAD baseline computed
from the same noisy streams), fault-detection latency, and false-alarm
rate. Results are reported as distributions (mean/std/percentiles), not
single numbers (guide Gap #1, second self-review pass).

Pre-declared target (guide Phase 7 item 29, Section 1.2): for COTS-grade
sensors of this class, steady-state attitude error should land in the
sub-degree-to-few-degree range, not arcsecond-level performance. The UKF
should also clearly outperform the single-sample TRIAD baseline, or
something upstream is wrong (guide Gap #4, first self-review pass).

NOTE ON DEFAULTS: the per-call cost of the (unoptimized, pure-Python/numpy)
UKF predict/update is roughly 1 ms and 0.5 ms respectively. The guide asks
for "hundreds, not one" trials; running hundreds of trials at full gyro
rate (100 Hz) and multi-minute duration takes on the order of tens of
minutes. The defaults below are a fast sanity-check configuration; pass
--n-trials 200 --duration 60 for the full evaluation the guide describes.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dynamics import propagate, quat_normalize, quat_to_dcm
from earth_field import field_dipole, nominal_leo_position_km
from sensors import GyroModel, MagnetometerModel, SunSensorModel
from triad import triad_quat
from ukf import MultiplicativeUKF
from detector import ChiSquareDetector
import faults

# The guide's target is "sub-degree to a few degrees, not arcsecond-level"
# (Section 1.2 / Phase 7 item 29) -- i.e. this is a sanity range meant to
# exclude implausibly perfect (arcsecond-class, ~2.8e-4 deg) results, not a
# strict floor. 0.01 deg is well above arcsecond level; 5 deg is "a few
# degrees."
TARGET_ERROR_DEG_MIN = 0.01
TARGET_ERROR_DEG_MAX = 5.0


def _quat_angle_error_deg(q1, q2):
    d = abs(np.dot(q1, q2))
    d = np.clip(d, -1.0, 1.0)
    return np.degrees(2.0 * np.arccos(d))


def run_single_trial(seed, duration_s=30.0, dt=0.01, mag_sun_rate_hz=10.0,
                      fault_time_s=None, steady_state_window_s=5.0):
    """Run one trial: dynamics -> sensors -> UKF (+ TRIAD baseline),
    with a magnetometer bias-jump fault injected at fault_time_s (defaults
    to 2/3 of the way through the run).

    Returns a dict of per-trial metrics.
    """
    rng = np.random.default_rng(seed)
    if fault_time_s is None:
        fault_time_s = (2.0 / 3.0) * duration_s

    n_steps = int(round(duration_s / dt))
    mag_sun_period = max(1, int(round(1.0 / (mag_sun_rate_hz * dt))))

    q0_true = quat_normalize(rng.normal(size=4))
    omega_true = np.array([0.05, -0.03, 0.02])
    true_traj = propagate(q0_true, lambda t: omega_true, dt, n_steps)

    r_pos = nominal_leo_position_km(altitude_km=550.0,
                                     lat_deg=rng.uniform(-60, 60),
                                     lon_deg=rng.uniform(-180, 180))
    B_inertial = field_dipole(r_pos)
    sun_inertial = np.array([1.0, 0.0, 0.0])

    gyro = GyroModel(rng=rng)
    mag = MagnetometerModel(noise_std_nT=0.7, rng=rng)
    sun = SunSensorModel(accuracy_deg=0.5, rng=rng)

    A0_true = quat_to_dcm(true_traj[0])
    b1_0 = sun.sample(sun_inertial, A0_true)
    b2_0 = mag.sample(B_inertial, A0_true)

    P0 = np.diag([1e-4] * 3 + [1e-10] * 3)
    ukf = MultiplicativeUKF.from_triad(sun_inertial, B_inertial, b1_0, b2_0,
                                        bias0=[0, 0, 0], P0=P0)

    Q = np.diag([gyro.arw_rad_per_sqrt_s ** 2 * dt] * 3 + [gyro.sigma_rw ** 2 * dt] * 3)
    R_mag = np.diag([mag.noise_std_nT ** 2] * 3)
    R_sun = np.diag([sun.sigma_rad ** 2] * 3)
    detector = ChiSquareDetector(dof=3, confidence=0.95, inflation_factor=10.0)

    # Steady-state error is measured in the tail of the *clean* (pre-fault)
    # period, not the tail of the whole trial -- otherwise this window can
    # fall entirely after the fault is injected and never overlap with the
    # "t < fault_time_s" condition below.
    steady_window_start = fault_time_s - steady_state_window_s

    ukf_errors_deg = []
    triad_errors_deg = []
    n_false_alarms = 0
    n_clean_updates = 0
    detection_latency_samples = None
    n_updates_since_fault = 0
    fault_injected = False

    for k in range(1, n_steps + 1):
        t = k * dt
        omega_meas = gyro.sample(omega_true, dt)
        ukf.predict(omega_meas, dt, Q)

        A_true_k = quat_to_dcm(true_traj[k])

        if k % mag_sun_period == 0:
            b_sun = sun.sample(sun_inertial, A_true_k)
            b_mag_true_noise = mag.sample(B_inertial, A_true_k)

            if t >= fault_time_s:
                fault_injected = True
                b_mag = b_mag_true_noise + faults.MAGNETOMETER_BIAS_JUMP_NT
            else:
                b_mag = b_mag_true_noise

            _, _, detected_sun, _ = ukf.update_vector_adaptive(b_sun, sun_inertial, R_sun, detector)
            _, _, detected_mag, _ = ukf.update_vector_adaptive(b_mag, B_inertial, R_mag, detector)
            detected = detected_sun or detected_mag

            if t < fault_time_s:
                n_clean_updates += 1
                if detected:
                    n_false_alarms += 1
            else:
                n_updates_since_fault += 1
                if detected and detection_latency_samples is None:
                    detection_latency_samples = n_updates_since_fault

            if t >= steady_window_start and t < fault_time_s:
                ukf_errors_deg.append(_quat_angle_error_deg(ukf.q, true_traj[k]))
                q_triad = triad_quat(sun_inertial, B_inertial, b_sun, b_mag)
                triad_errors_deg.append(_quat_angle_error_deg(q_triad, true_traj[k]))

    return {
        "seed": seed,
        "ukf_steady_state_error_deg": float(np.mean(ukf_errors_deg)) if ukf_errors_deg else np.nan,
        "triad_steady_state_error_deg": float(np.mean(triad_errors_deg)) if triad_errors_deg else np.nan,
        "false_alarm_rate": n_false_alarms / n_clean_updates if n_clean_updates else np.nan,
        "detection_latency_samples": detection_latency_samples,
        "fault_injected": fault_injected,
    }


def run_monte_carlo(n_trials=50, duration_s=30.0, dt=0.01, mag_sun_rate_hz=10.0,
                     output_dir="results"):
    trials = [run_single_trial(seed, duration_s=duration_s, dt=dt,
                                mag_sun_rate_hz=mag_sun_rate_hz)
              for seed in range(n_trials)]

    ukf_err = np.array([t["ukf_steady_state_error_deg"] for t in trials])
    triad_err = np.array([t["triad_steady_state_error_deg"] for t in trials])
    false_alarm = np.array([t["false_alarm_rate"] for t in trials])
    latencies = np.array([t["detection_latency_samples"] for t in trials
                           if t["detection_latency_samples"] is not None], dtype=float)

    def _summary(x):
        x = x[~np.isnan(x)] if np.issubdtype(x.dtype, np.floating) else x
        if len(x) == 0:
            return {"mean": np.nan, "std": np.nan, "p50": np.nan, "p95": np.nan}
        return {
            "mean": float(np.mean(x)),
            "std": float(np.std(x)),
            "p50": float(np.percentile(x, 50)),
            "p95": float(np.percentile(x, 95)),
        }

    summary = {
        "n_trials": n_trials,
        "ukf_error_deg": _summary(ukf_err),
        "triad_error_deg": _summary(triad_err),
        "false_alarm_rate": _summary(false_alarm),
        "detection_latency_samples": _summary(latencies),
    }

    os.makedirs(output_dir, exist_ok=True)
    _plot_results(ukf_err, triad_err, false_alarm, latencies, output_dir)
    _print_report(summary)
    return summary, trials


def _plot_results(ukf_err, triad_err, false_alarm, latencies, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].hist(ukf_err[~np.isnan(ukf_err)], bins=20, alpha=0.6, label="UKF")
    axes[0].hist(triad_err[~np.isnan(triad_err)], bins=20, alpha=0.6, label="TRIAD")
    axes[0].axvspan(TARGET_ERROR_DEG_MIN, TARGET_ERROR_DEG_MAX, color="green", alpha=0.1,
                    label="target range")
    axes[0].set_xlabel("Steady-state attitude error (deg)")
    axes[0].set_ylabel("Count")
    axes[0].legend()
    axes[0].set_title("UKF vs TRIAD error")

    axes[1].hist(false_alarm[~np.isnan(false_alarm)], bins=20, color="tab:orange")
    axes[1].set_xlabel("False-alarm rate (per clean-run update)")
    axes[1].set_title("False-alarm rate distribution")

    if len(latencies) > 0:
        axes[2].hist(latencies, bins=20, color="tab:red")
    axes[2].set_xlabel("Detection latency (updates after fault onset)")
    axes[2].set_title("Detection latency distribution")

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "monte_carlo_results.png"), dpi=150)
    plt.close(fig)


def _print_report(summary):
    print(f"Monte Carlo evaluation over {summary['n_trials']} trials")
    print("-" * 60)
    print(f"UKF steady-state error (deg):   mean={summary['ukf_error_deg']['mean']:.4f} "
          f"std={summary['ukf_error_deg']['std']:.4f} "
          f"p50={summary['ukf_error_deg']['p50']:.4f} p95={summary['ukf_error_deg']['p95']:.4f}")
    print(f"TRIAD steady-state error (deg): mean={summary['triad_error_deg']['mean']:.4f} "
          f"std={summary['triad_error_deg']['std']:.4f} "
          f"p50={summary['triad_error_deg']['p50']:.4f} p95={summary['triad_error_deg']['p95']:.4f}")
    print(f"False-alarm rate:               mean={summary['false_alarm_rate']['mean']:.4f} "
          f"std={summary['false_alarm_rate']['std']:.4f}")
    print(f"Detection latency (updates):    mean={summary['detection_latency_samples']['mean']:.2f} "
          f"std={summary['detection_latency_samples']['std']:.2f} "
          f"p95={summary['detection_latency_samples']['p95']:.2f}")
    print("-" * 60)

    ukf_mean = summary["ukf_error_deg"]["mean"]
    triad_mean = summary["triad_error_deg"]["mean"]
    print(f"UKF outperforms TRIAD: {ukf_mean < triad_mean} "
          f"({ukf_mean:.4f} deg vs {triad_mean:.4f} deg)")
    in_range = TARGET_ERROR_DEG_MIN <= ukf_mean <= TARGET_ERROR_DEG_MAX
    print(f"UKF error within pre-declared target range "
          f"[{TARGET_ERROR_DEG_MIN}, {TARGET_ERROR_DEG_MAX}] deg: {in_range}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monte Carlo UKF evaluation")
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--mag-sun-rate-hz", type=float, default=10.0)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    run_monte_carlo(n_trials=args.n_trials, duration_s=args.duration, dt=args.dt,
                     mag_sun_rate_hz=args.mag_sun_rate_hz, output_dir=args.output_dir)
