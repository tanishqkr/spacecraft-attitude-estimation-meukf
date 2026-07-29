"""Fast smoke test for the Phase 7 Monte Carlo harness -- checks the
pipeline runs end-to-end and returns sane structure. The full "hundreds of
trials" evaluation described in the guide is run separately via
`python monte_carlo.py --n-trials 200 --duration 60` since it is too slow
for the default pytest run.
"""
import numpy as np

from monte_carlo import run_single_trial, run_monte_carlo


def test_single_trial_returns_sane_metrics():
    result = run_single_trial(seed=0, duration_s=5.0, dt=0.02, mag_sun_rate_hz=10.0)
    assert result["fault_injected"] in (True, False)
    assert not np.isnan(result["ukf_steady_state_error_deg"])
    assert not np.isnan(result["triad_steady_state_error_deg"])
    assert 0.0 <= result["ukf_steady_state_error_deg"] < 30.0
    assert 0.0 <= result["triad_steady_state_error_deg"] < 30.0


def test_monte_carlo_smoke_runs_and_ukf_beats_triad(tmp_path):
    summary, trials = run_monte_carlo(n_trials=5, duration_s=6.0, dt=0.02,
                                       mag_sun_rate_hz=10.0,
                                       output_dir=str(tmp_path))
    assert summary["n_trials"] == 5
    assert summary["ukf_error_deg"]["mean"] < summary["triad_error_deg"]["mean"]
    assert (tmp_path / "monte_carlo_results.png").exists()
