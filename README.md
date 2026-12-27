# vpin_math

OU–Poisson compound-Poisson model for signed trading volume and rolling
volume SOI. Adapted from `C:\GIT\VPIN_Latent` (data/clocks/BVC infrastructure
reused standalone); the Beta latent-state methodology is replaced by a
**moment-matched Gaussian quasi-likelihood** estimation of a latent
compound-Poisson model. Full specification: `requirement.md`.
Methodology contract / interpretation rules: `Skills.md`.

## Model in one paragraph

Latent state $S_t=[X_t, A_t]$: directional pressure $X_t$ and log activity
$A_t$, correlated Ornstein–Uhlenbeck factors. Buy/sell Poisson arrivals have
intensities $e^{A_t}\operatorname{logistic}(X_t)$ and
$e^{A_t}(1-\operatorname{logistic}(X_t))$; trade sizes are positive marks
with raw moments $m_1=E[M]$, $m_2=E[M^2]$. Signed volume is compound-Poisson
with $E[D\mid S]=\Delta e^{A} m_1 \tanh(X/2)$ and
$\operatorname{Var}(D\mid S)=\Delta e^{A} m_2$. Estimation approximates
$D\mid S$ by a Gaussian with those moments (quasi-likelihood, UKF filter,
multi-start L-BFGS-B). The empirical observation is BVC-estimated signed
volume $\hat D_j$ per fixed-volume bucket plus $\log\Delta_j$.

## Layout

Flat modules under `src/` (add `src` to `sys.path`, import directly):

| Module | Responsibility |
|---|---|
| `data.py` | File loaders + NSE kdb loading, canonical schema (`ts` UTC, `day`, `symbol`, `price`, `vol`, `trade_id`, `exchange`) |
| `clocks.py` | Calendar/transaction/volume/multifractal buckets at 1/5/15min, day-1 derived bucket targets |
| `bvc.py` | Bulk Volume Classification (past-only volatility, Normal/Student-t CDF) |
| `observation.py` | BVC frame → model frame (`D_hat` raw signed volume, `dt`, `log_dt`); mark moments $m_1,m_2$ |
| `ou_poisson.py` | Exact OU transitions, arrival intensities, compound-Poisson moments, nested models M0–M4 |
| `filter_ukf.py` | UKF (default) / EKF Gaussian quasi-filter, innovations, quasi-nll |
| `estimation.py` | Transforms, initial values, multi-start L-BFGS-B calibration |
| `imbalance.py` | Rolling SOI (signed, primary) and VPIN-style (absolute, secondary) |
| `forecasts.py` | Joint OU predictive distributions, normalized and D-unit forecasts, causal q90 deviation breaches |
| `simulation.py` | Synthetic OU–Poisson DGP + parameter-recovery experiments |
| `diagnostics.py` | Level diagnostics L1 activity → L2 directional → L3 buy/sell volumes → L4 imbalance → L5 rolling SOI/VPIN-style, plus roll-up summary |
| `plots.py` | Price/state/duration/rolling/residual/return panels (gapless bucket axis) |
| `pipeline.py` | `run_pipeline(config)` orchestration + `EXAMPLE_CONFIG` + multi-symbol loader |

## Notebooks

- `ou_poisson.ipynb` — combined staged demo (mirrors `VPIN_Latent/vpin_latent.ipynb`):
  single edit-point setup from YAML, small helper functions, parallel
  `fit_frames`/`fit_params`/`fit_starts` dicts, slice-and-dice inspect cells,
  diagnostics/plots inline, guarded batch cell.
- `ou_poisson_phase1_calibrate.ipynb` — setup cell is the single edit point
  (`TICKER`, `SERIES_LIST`, `CALIB_DAYS_FIRST`, `SEED`, `USE_SYNTHETIC`);
  stages: load → marks → buckets/BVC/model frame → rolling → calibrate → save
  `result/<TICKER>/` bundle. Set `USE_SYNTHETIC=True` to run without kdb.
- `ou_poisson_phase2_diagnostics.ipynb` — local, no kdb/`pykx`; loads the
  Phase-1 bundle into the same variable names and runs diagnostics, plots,
  nested-model and $R_D$ robustness refits, and exports figures.

## Script / CLI quickstart

```bash
pip install pandas numpy scipy matplotlib pyarrow pyyaml pytest
pip install pykx   # only for the kdb data source
pip install pytest # tests only

python src/run.py --config config/nse_kdb.yaml --symbols RELIANCE --no-plots
python src/run.py --symbols RELIANCE --start 03012022 --end 20012022 --out result/cli_run

# Batch (e.g. 10 tickers): per-ticker tree under results/<TICKER>/ with
# parquet frames, CSV twins (filtered/rolling/parameters/forecast_scores),
# PNG plots (incl. plots/returns/), plus results/batch_summary.csv + manifest.json
python src/run.py --config config/nse_kdb.yaml --symbols RELIANCE,TCS,INFY --out results
python -m pytest tests -q
```

```python
import sys
sys.path.insert(0, "src")
from copy import deepcopy
from pipeline import run_pipeline, EXAMPLE_CONFIG

config = deepcopy(EXAMPLE_CONFIG)   # source="kdb", RELIANCE, volume clock by default
results = run_pipeline(config)
print(results["marks"])             # m1, m2 fixed from trade sizes
print({k: len(v) for k, v in results["ou_poisson"].items()})
```

## Configuration essentials

- **Series**: `model.series` defaults to the fixed-volume clock
  (`volume_1min/5min/15min`); all 12 clock×interval series are built but
  only listed series are modelled. `clocks.derive_bucket_params=True`
  derives targets from the first trading day only (VPIN method).
- **Marks**: `m1, m2` are estimated from raw unsigned trade sizes and held
  fixed during structural estimation (or set explicitly in `marks:`).
- **Activity anchor**: `model.c_delta_mode="anchored"` (default) fixes
  $c_\Delta=\log(V^{target}/m_1)$ from the bucket target, anchoring
  $\Delta m_1 e^A\approx V^{target}$ (physical arrivals); `"free"` estimates
  $c_\Delta$ jointly (legacy variant). Validate with
  `diagnostics.activity_validation` (ratios should centre on 1).
- **`R_D`**: fixed BVC/measurement-variance sensitivity parameter
  (`model.r_d`), exercised over a grid in Phase 2 — not freely estimated.
- **Calibration**: first `model.calibration_days_first` trading days
  (default 5); validation/test splits are chronological day counts after
  that; parameters are then held fixed. Filter resets daily.
- **Time**: `model.time_unit` (default minutes) is used consistently for
  `dt`, OU transitions and $\kappa$; half-lives are reported in that unit.
- **Nested models**: `model.model` ∈ M0..M4 (constant → independent OU →
  full correlated OU); see `ou_poisson.MODEL_FREE`.

## Outputs (under `config["output"]["root"]`, default `result/<TICKER>/`)

```
buckets.parquet | bvc.parquet | model_frame.parquet | rolling.parquet
ou_poisson_state.parquet        # filtered X/A, fitted/predicted D, innovations, residuals,
                                # plugin fc_h*, predictive fc_mean/quantiles/probabilities + breaches
optimizer_starts.csv            # every multi-start result
ou_poisson_parameters.json      # per-series params + half-lives + convergence
mark_moments.json / mark_moments_daily.csv
diagnostics_summary.csv
run_summary.json | run_manifest.json   # git commit, config hash, seed, versions
plots/<series>/...              # state-price, states, rolling SOI/VPIN, per-horizon forecast-vs-actual
```

### Predictive forecasts

Forecast distributions start from the UKF filtered joint mean and covariance,
propagate both OU states with the exact transition covariance (including the
cross-covariance), then draw signed-volume observations from the existing
moment-matched Gaussian approximation. `fc_h{h}` remains the legacy plug-in
forecast. `fc_plugin_h{h}` applies `tanh` to the mean state propagated under
the same duration convention as the distribution, for an apples-to-apples
comparison. `fc_tanh_mean_h{h}` separately reports the integrated directional
mean E[tanh(X/2)], so it can be compared directly with the tanh of the
predictive mean state. Distribution summaries use `fc_mean_h{h}`, `fc_median_h{h}`,
quantiles, sign/extreme probabilities, and D-unit summaries. `forecast_scores.csv`
includes interval coverage and widths, quantile-based approximate CRPS,
Gaussian approximate log score, Brier scores, and plug-in/integrated RMSE;
`forecast_calibration.csv` contains extreme-event reliability bins.
`fcD_var_observation_h{h}` and `fcD_var_state_h{h}` retain the two terms in
the law of total variance; `fcD_var_total_h{h}` is their simulated combined
variance (up to Monte Carlo error).
The existing breach marker means the absolute residual from the legacy
plug-in forecast exceeded the causal rolling quantile of prior absolute
residuals at the configured level; its threshold is shifted by one row.

The default `forecasts.dt_mode: target` uses the nominal interval encoded by
fixed-volume series names (1, 5, or 15 minutes), or configured `target_dt` for
other series, at each future step and fixed `volume_target` for normalized
imbalance. It is an operational convention available at forecast time. Modes
`actual` and `median` are retained for conditional/pseudo-forecasts; `actual`
uses realized future bucket durations. `fc_duration_mode_h{h}` records the
chosen duration convention. Gaussian signed-volume draws are
unbounded, so `fc_outside_bounds_h{h}` reports the fraction outside the BVC
range instead of clipping samples. These forecasts describe the approximation,
not true aggressor-side volume.

## Interpretation

BVC buy/sell volume is an **estimate**, not aggressor-labelled flow.
Skellam describes signed arrival *counts*, not signed volume; the Gaussian
form is a moment-matched approximation, not the exact compound-Poisson law.
Bucket durations are endogenous stopping times, so the $\log\Delta$
equation is an approximation. Rolling SOI allows cancellation; VPIN-style
accumulates $|\hat D_j|$ — never substitute $|\sum \hat D_j|$.
High imbalance alone is not evidence of informed/toxic flow. See
`Skills.md` and `requirement.md` §20.
