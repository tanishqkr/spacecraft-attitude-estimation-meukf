# Spacecraft Attitude Estimation with an Error-State Multiplicative UKF

A ground-up implementation of a multiplicative-error Unscented Kalman
Filter (UKF) for spacecraft attitude + gyro bias estimation, built
following `UKF_Attitude_Estimation_Implementation_Guide.docx` phase by
phase, with a runnable, tested artifact at the end of each phase.

## Scope

**In scope:** 7-state estimation (attitude quaternion + 3-axis gyro
bias), rigid-body attitude kinematics, datasheet-grounded sensor models
(gyro, magnetometer, sun-sensor-equivalent), a multiplicative-error UKF,
a deterministic TRIAD baseline, fault injection + chi-square innovation
fault detection with adaptive covariance inflation, and Monte Carlo
evaluation.

**Explicitly out of scope:** any control loop or actuator model (reaction
wheels, magnetorquers, thrusters), orbital translation dynamics (position
is never propagated, only attitude), and star-tracker-class accuracy
claims. This is a pure estimation study.

## Repository layout

```
dynamics.py      rigid-body quaternion kinematics, RK4 integrator
triad.py         TRIAD algorithm (baseline + filter init)
earth_field.py   tilted-dipole Earth magnetic field model
sensors.py       gyro, magnetometer, sun-sensor-equivalent models
ukf.py           multiplicative-error UKF: predict / update
faults.py        gyro drift, magnetometer bias jump, dropout
detector.py      chi-square innovation test, adaptive inflation
monte_carlo.py   multi-seed evaluation harness + plotting
test_*.py        unit tests, one file per module (pytest)
requirements.txt pinned dependency versions
results/         Monte Carlo output plots
```

## Environment

Conda environment `ukf`, Python 3.11, dependencies pinned in
`requirements.txt` (numpy 2.4.6, scipy 1.17.1, matplotlib 3.11.0,
pytest 9.0.3). No network access is required at runtime.

```
conda activate ukf
pytest                      # full unit test suite (~30 tests, seconds)
python monte_carlo.py --n-trials 200 --duration 60   # full evaluation
```

## Datasheet / literature sources (Section 2 of the guide)

| Component | Real part | Key spec used | Status |
|---|---|---|---|
| Gyroscope | AAC Clyde Space PG400 | ARW 0.23 deg/sqrt(hr); bias instability 1 deg/hr | Used directly, values given in the guide |
| Magnetometer | LEMI-011B fluxgate | 0.7 nT rms noise at 12.83 Hz | Used directly, values given in the guide |
| Sun sensor | CubeSatShop NSS | +/-0.5 deg accuracy | Used directly, values given in the guide |
| Earth field | Tilted dipole (IGRF not yet vendored) | B0 ~ dominant IGRF g10 magnitude, Re = 6371.2 km | Dipole only; IGRF swap-in deferred (see below) |

**Fault types and detection thresholds** (guide Section 2.2, Phase 5 item
20) -- sourced by live web search during implementation, since the guide
named the papers but not the specific figures:

- **Fault-Tolerant Spacecraft Attitude Determination using State
  Estimation Techniques**, arXiv:2506.21016 (June 2025). Used directly:
  - Chi-square per-sensor isolation threshold: chi^2_{3, 0.95} (~7.815),
    for 3-dimensional measurements -- matches this project's 3-component
    magnetometer/sun-sensor vector updates exactly (`detector.py`).
  - Sensor dropout duration: 10 s (`faults.py`).
  - Gyro drift-ramp target magnitude: [0.02, -0.015, 0.01] deg/s, taken
    from this paper's injected gyro bias vector (`faults.py`).
- **Kinatas, E. and Hajiyev, C., "Adaptive Fault-Tolerant Multiplicative
  Attitude Filtering for Small Satellites,"** Int. J. Adaptive Control and
  Signal Processing, 39(1), 2025, pp. 152-162. The abstract/metadata were
  accessible (probabilistic innovation-tracking adaptive filter, tested on
  magnetometer + sun-sensor faults -- matching this project's sensor
  suite) but the full paper is paywalled, so its exact numeric fault
  magnitudes could not be pulled. Only the qualitative choice to fault the
  magnetometer/sun-sensor (rather than gyro/star-tracker, as in the arXiv
  paper) is attributed to it.
- **Magnetometer bias-jump magnitude is NOT paper-sourced**: neither paper
  gives a directly transferable nT-scale figure (the arXiv model's
  magnetometer noise is expressed in quaternion/covariance space, not raw
  vector nT). Chosen independently as ~50x the LEMI-011B noise floor
  (35 nT vs. 0.7 nT rms), documented in `faults.py`.

## Modeling assumptions (no literature-specified simulation form existed)

- **Gyro bias instability -> random walk:** the datasheet's 1 deg/hr
  bias-instability figure is treated as the 1-hour standard deviation of a
  random-walk bias process (a simplification of the true Allan-variance
  flicker-noise floor; adequate for a coarse-sensor-class study).
- **Magnetometer noise:** the 0.7 nT rms figure (measured at 12.83 Hz) is
  applied as the per-sample noise std of each body-frame field component
  at whatever discrete rate the simulation uses, since it is reported as
  an rms level rather than a spectral density.
- **Sun sensor accuracy:** +/-0.5 deg is treated as a 1-sigma angular
  error about a random axis perpendicular to the true direction
  (small-angle approximation).
- **Vector-measurement R:** the sun-sensor's true noise is tangent-plane
  (2 DOF on the unit sphere), but `ukf.py` uses a full 3x3 diagonal R as a
  standard simplification rather than a rank-deficient tangent-plane
  covariance.
- **Satellite position:** since orbital translation is out of scope, the
  dipole field is evaluated at a fixed representative nominal-LEO point
  (`earth_field.nominal_leo_position_km`), not a propagated trajectory.

## IGRF (Phase 2 item 11) -- deferred

The guide recommends validating the pipeline against the tilted-dipole
model first, then swapping in IGRF behind the same interface. That swap
has not been done: it requires either vendoring the IGRF-14 `.shc`
coefficient file or a `ppigrf`/`pyIGRF` dependency, and the dipole model
was sufficient to pass every phase's validation (Phase 4 zero-noise exact
tracking in particular). Left as a follow-up if higher-fidelity field
geometry is needed.

## Test results by phase

All unit tests pass (`pytest`, ~30 tests). Highlights:

- **Phase 1:** RK4 quaternion propagation holds unit norm to 1e-10 over
  200,000 steps; TRIAD recovers exact attitude from noiseless vectors
  across 50 random trials.
- **Phase 4 (zero-noise exact tracking, the guide's primary correctness
  gate):** with simulated sensor noise off, the UKF's attitude error
  stayed below 1e-6 rad and bias error below 1e-8 rad/s over a 20 s / 2000
  gyro-step run with 200 magnetometer + sun-sensor updates.
- **Phase 6 (fault detector):** false-alarm rate on a clean 500-update run
  stayed within the expected ~5% (95%-confidence) ballpark; a magnetometer
  bias-jump fault was detected within 1 update of injection.

## Monte Carlo evaluation (Phase 7)

Results from `python monte_carlo.py --n-trials 50 --duration 30` (fixed
trajectory + magnetometer bias-jump fault scenario, 50 independent noise
seeds; plot in `results/monte_carlo_results.png`):

| Metric | mean | std | p50 | p95 |
|---|---|---|---|---|
| UKF steady-state error (deg) | 0.0334 | 0.0261 | 0.0270 | 0.0759 |
| TRIAD steady-state error (deg) | 0.4846 | 0.1294 | 0.4531 | 0.6786 |
| False-alarm rate | 0.0543 | 0.0169 | -- | -- |
| Detection latency (updates) | 1.00 | 0.00 | -- | p95 = 1.00 |

- **UKF clearly outperforms TRIAD**: ~14.5x lower mean steady-state error
  (0.033 deg vs. 0.485 deg), fusing the same noisy measurement streams
  over time rather than a single instantaneous vector pair.
- **False-alarm rate (~5.4%) matches the chi-square design's nominal ~5%**
  at 95% confidence -- a good calibration check on the detector.
- **Detection latency is 1 update** for every trial: the injected 35 nT
  magnetometer bias jump is large relative to the 0.7 nT noise floor, so
  detection is effectively immediate.
- **UKF error (0.033 deg mean) falls within the pre-declared target
  range**, well above arcsecond level and well below "a few degrees."

**Pre-declared target** (guide Section 1.2 / Phase 7 item 29): for
COTS-grade sensors of this class, steady-state attitude error should fall
in the sub-degree-to-few-degree range -- this is a sanity band meant to
exclude implausibly perfect, arcsecond-class (~2.8e-4 deg) results, not a
strict floor.

Run the full evaluation yourself with:
```
python monte_carlo.py --n-trials 200 --duration 60
```
(the default `--n-trials 50 --duration 30` is a faster sanity-check
configuration; see the module docstring in `monte_carlo.py` for the
per-call cost that motivates this).

## Known limitations

- IGRF not yet vendored (dipole model only; see above).
- Kinatas 2025's exact fault magnitudes are not available (paywalled
  beyond the abstract); only the arXiv 2506.21016 paper's numbers are used
  quantitatively.
- Vector-measurement R uses a full 3x3 diagonal covariance rather than a
  rank-deficient tangent-plane model for unit-vector sensors.
