# `detailed_ou.ipynb` — Detailed Guide

A self-contained research notebook for the OU–Poisson compound-Poisson model.
Everything (data generation/loading, all four clocks, BVC, legacy VPIN, calibration,
forecasting, diagnostics, plots, performance summary, hypothesis experiments) is
**defined inside the notebook**. Only `numpy / pandas / scipy / matplotlib` (+ stdlib)
are imported — no `src/` imports, no kdb needed for the default synthetic path.

This document explains every function, variable, and parameter, what results to
expect, and **what “good” looks like** (including the failure signatures seen in
real runs of the sibling pipeline: $\sigma_X\to0$ collapse on one dataset,
$\sigma_X\to220$ saturation on another).

---

## 1. How to run it

1. Open `detailed_ou.ipynb`, select a Python kernel with numpy/pandas/scipy/matplotlib.
2. Edit only the `CONFIG` cell (§1).
3. Run top-to-bottom. Default `data_source="synthetic"` generates 15 trading days of
   trades in-memory — no files, no kdb, no `pyarrow` needed.
4. For real trades set `data_source="csv"` and `data_path` to a CSV with columns
   `date,time,sym,tradeID,price,qty` (NSE style; session 09:15–15:30 IST assumed).
5. Hypothesis experiments (§13) are guarded by `CONFIG["run_experiments"]` (default
   `False`) because they refit the model several times.

Structure: §1 setup/helpers · §2 data & clocks · §3 BVC + legacy VPIN · §4 marks &
model frame · §5 model definition · §6 filter · §7 calibration · §8 forecasts ·
§9 diagnostics · §10 plots · §11 end-to-end fit · §12 performance summary ·
§13 experiments H1–H6 · §14 conclusions/caveats.

---

## 2. `CONFIG` parameters (the single edit point, §1)

| Key | Default | Meaning | Good / suspicious |
|---|---|---|---|
| `symbol` | `"DEMO"` | Label used for synthetic trades / CSV symbol column | — |
| `data_source` | `"synthetic"` | `"synthetic"` (in-memory) or `"csv"` (file) | synthetic for smoke tests |
| `data_path` | `"data/trades.csv"` | CSV path when `data_source="csv"` | — |
| `synthetic_days` | 15 | Days generated (375 one-minute steps/day) | ≥15 so calib/val/test/rest exist |
| `session_start_utc` | `"03:45"` | 09:15 IST in UTC; calendar-bucket anchor | keep for NSE |
| `intervals_min` | `[1,5,15]` | Clock intervals built (all 4 clocks × these) | — |
| `series_list` | `volume_1/5/15min` | Series actually **modelled**; other 8 clocks built for return-shape comparison only | add clocks here to calibrate them too |
| `calibration_days` | 5 | First N trading days used to fit | ⚠️ 5d is *small*: 5-min ≈ 375–435 obs. **10–20d is the honest setting** (H1 tests this) |
| `validation_days`, `test_days` | 5, 5 | Chronological splits after calibration (never shuffled) | keep ≥3 each |
| `model` | `"M4"` | Nested ladder M0–M4 (see §7 below) | M2 is the defensible baseline if M4 adds nothing |
| `anchored` | `True` | `True`: $c_\Delta=\log(V^{target}/m_1)$ **fixed**; `False`: $c_\Delta$ estimated | anchored = physical activity level (H2) |
| `filter` | `"ukf"` | `"ukf"` sigma-point (default) or `"ekf"` linearisation benchmark | compare in H-experiments if suspicious |
| `R_D` | `0.0` | Extra BVC/measurement variance (shares²), **fixed sensitivity parameter** | never trust a single value; grid it |
| `n_starts`, `maxiter` | 2, 80 | Deterministic multi-start L-BFGS-B budget | starts must agree (see §9) |
| `seed` | 42 | All RNGs (synthetic data, starts, simulations) | fixed for reproducibility |
| `horizons` | `[1,5,15]` | Block-anchor forecast horizons in **buckets** | — |
| `breach_quantile/window` | 0.90 / 250 | Causal rolling q90 of $\lvert$deviation$\rvert$ (shift-1) | breach rate ≈10% *by construction* — never a success metric |
| `bvc_cdf` | `"normal"` | `"normal"` or `"student_t"` allocation CDF | compare both (§3) |
| `vol_window` | 50 | Past-only volatility window for BVC (min periods 20 in code) | leakage-free by construction |
| `rolling_window` | 50 | Window for legacy VPIN and SOI/VPIN-style | warm-up NaNs are expected, never zero-fill |
| `reset_daily_filter` | `True` | Restart filter at stationary mean each symbol-day | affects first buckets/day only (H5) |
| `run_experiments` | `False` | Enables §13 refits (slow) | toggle per experiment |

---

## 3. Functions inventory

### Helpers (§1)
- `show(df, cols=None, n=5)` — display first `n` rows (optionally `cols`).
- `shape_table(frames)` — dict of frames → one-row-per-series shape table (use after every stage).
- `slice_series(df, start_day, end_day)` — date-sliced copy; all plot functions accept slices unchanged.

### Data & clocks (§2)
- `synthetic_trades(symbol, n_days, trades_per_min, seed)` → canonical `trades_df`.
  Price = random walk with **regime drift** (sign redrawn every 30 min) so directional
  persistence exists to be found (or not). Columns: `ts` (UTC), `day`, `symbol`, `price`, `vol`, `trade_id`.
- `load_trades_csv(path)` — minimal NSE-style CSV → same canonical schema (timestamps
  built as local date+time, converted Asia/Kolkata → UTC).
- `_aggregate(df, clock)` — internal: grouped trades → OHLCV bucket rows
  (`BUCKET_COLS`: `bucket_start/end` = first/last trade ts in bucket — note `duration_seconds`
  is last−first *trade*, while model `dt` (§4) is bucket-end to bucket-end).
- `calendar_buckets(trades, interval_min)` — fixed clock intervals from session start.
- `transaction_buckets(trades, trades_per_bucket)` — fixed trade-count buckets (trades indivisible).
- `volume_buckets(trades, volume_per_bucket)` — fixed-volume buckets (target may overshoot by last trade).
- `multifractal_buckets(trades, buckets_per_day, scales)` — simplified activity clock:
  1-min trade-count activity → trailing scale means normalised by within-day mean →
  equal-weight combined activity → equal-activity buckets. *Inspired* clock, not a calibrated multifractal model.
- `derive_targets(trades, intervals)` — day-1 targets per symbol×interval:
  `trades_per_bucket`, `volume_per_bucket` = first-day totals ÷ buckets-per-day (VPIN method), held fixed.
- `build_all_clocks(trades, intervals)` → `(clocks, targets)`; `clocks` keys
  `"<clock>_<m>min"` (12 entries for 1/5/15), built per symbol for transaction/volume.

### BVC & legacy VPIN (§3)
- `classify_bvc(buckets, cdf, vol_window, vol_min, t_df)` → adds `return` (log, within day),
  `sigma` (**past-only**: shifted rolling vol, current return never scales itself),
  `z_score`, `buy_fraction` (0.5 neutral until sigma available / first bucket of day),
  `buy_volume`, `sell_volume`, `signed_imbalance` $=(B-S)/V\in[-1,1]$.
  *BVC output is an estimate, never aggressor-labelled flow.*
- `legacy_vpin(df, window, cdf_window)` — VPIN-repo definition: rolling **mean** of
  per-bucket $|B-S|/V$ (`legacy_vpin`) + past-only Normal CDF of that series (`legacy_cdf`).
  ⚠️ Not the same quantity as volume-weighted VPIN-style below.
- `rolling_soi_vpin(df, window)` — derived outputs: `soi_W` $=\sum\hat D/\sum V$ (signs cancel),
  `vpin_style_W` $=\sum|\hat D|/\sum V$ (absolute imbalance accumulates).

### Marks & model frame (§4)
- `mark_moments(trades)` → `{m1, m2, n, std, skew, excess_kurtosis}` from unsigned sizes.
  $m_2=E[M^2]$ is the **raw** second moment (`Var(M)=m2−m1²`). Fixed during fitting.
- `make_model_frame(bvc_df, target_volume)` → adds `D_hat` $=B-S$ (shares),
  `dt` (minutes between successive bucket ends within symbol-day; first bucket = own duration),
  `log_dt`, `volume_target` (constant anchor), `series`, `obs_valid`, keeps `signed_imbalance`.

### Model core (§5)
- `ou_transition(dt, p)` — **exact** irregular-time OU step: $\Phi=\mathrm{diag}(e^{-\kappa_X\Delta},e^{-\kappa_A\Delta})$,
  mean $\bar S\circ(1-\Phi)$, covariance $Q$ with $-e^{-\kappa\Delta}$ via `-expm1` (small-$\Delta$ stable).
  $Q_{XA}=\frac{\rho\sigma_X\sigma_A}{\kappa_X+\kappa_A}(1-e^{-(\kappa_X+\kappa_A)\Delta})$.
- `stationary_cov(p)` — $\mathrm{diag}$-anchored stationary covariance $\Sigma_\infty$.
- `obs_mean(state, dt, m1, c_delta)` — $h(S)=[c_\Delta-A,\ \Delta m_1 e^A\tanh(X/2)]$.
- `obs_cov(A, dt, m2, R_D, R_delta)` — $\mathrm{diag}(R_\Delta,\ \Delta m_2 e^A+R_D)$.
- `simulate_paths(p, m1, m2, ..., diffusion=True)` — synthetic DGP: OU states (exact steps,
  $dW$ included unless `diffusion=False`) → Poisson buy/sell arrivals
  ($e^A\operatorname{logistic}(\pm X)$; signed counts are Skellam, signed *volume* is compound-Poisson)
  → lognormal marks matched to $(m_1,m_2)$. Returns a model-frame-like DataFrame with `X_true/A_true`.

### Filter (§6)
- `run_filter(frame, p, m1, m2, R_D, c_delta, R_delta, method, reset_daily)` → `(filtered_df, quasi_nll)`.
  UKF: sigma points (α=0.5) through $h(S)$, state-dependent obs covariance averaged over points,
  Joseph-style PSD-safe updates. EKF: analytic Jacobian benchmark. Missing obs = prediction-only.
  Output columns: `X/A_pred` (one-step, no current obs), `X/A_filt` (uses current obs — **not a forecast**),
  `Pxx/Paa/Pxa_filt` (filtered covariance — needed for diffusion forecasts),
  `mu_D_pred/filt`, `var_D_pred/filt`, `innov_logdt_z/innov_D_z` (whitened 1-step innovations),
  `residual_D`, `std_residual_D`, `filter_nll`, `logdt_pred/filt`.

### Calibration (§7)
- `MODEL_FREE / MODEL_FIXED` — nested ladder: M0 both constant ($\sigma\!\approx\!0$ fixed),
  M1 OU-$X$ only, M2 OU-$A$ only, M3 independent OUs ($\rho=0$), M4 full correlated.
- `free_keys(model, anchored)` — free params (+`c_delta` only when not anchored; +`r_delta` always).
- `pack/unpack(theta, keys, base)` — transforms: exp (positive), $\mathrm{atanh}$ ($\rho$, scaled 0.995), identity else.
- `initial_params(frame, cfg)` — descriptive starts: $\bar X$ from buy-fraction logit,
  $\bar A$ from anchor/mean-$\log\Delta$, $\sigma$ from stationary sd 0.5 at $\kappa$ start. **Starts are not estimates.**
- `fit_model(frame, cfg)` → `(filtered_df, params, starts_df)`; L-BFGS-B multi-start (seeded perturbations),
  prints per start. `params` gains half-lives, `calibration_nll`, `full_nll`, `optimizer_success`.

### Forecasts (§8)
- `block_forecasts(frame, p, m1, m2, horizons, diffusion, R_D)` — anchors every $h$ buckets
  within symbol-day; adds `fc_h{h}` (normalized, ≈$\tanh(\hat X/2)$), `deviation_h{h}` $=y-$fc,
  `fcD_h{h}` (shares), `deviationD_h{h}` $=\hat D-$fcD, and if `diffusion=True` also `sdD_h{h}`.
  - `diffusion=False` (**plug-in**): propagate means only; $dW$ dropped.
  - `diffusion=True`: also propagate $P\leftarrow\Phi P\Phi^\top+Q$ from anchor `P*_filt`,
    integrate obs over $\mathcal N(\text{mean},P)$ with 5×5 Gauss–Hermite points →
    $E[\tanh(X/2)]$, $E[\hat D]$, $\mathrm{sd}(\hat D)$ (state uncertainty + mark variance).
  - `fc_h1` (plug-in) ≡ $\tanh(X^{pred}/2)$ exactly — asserted in §11 sanity cell.
- `add_breaches(frame, horizons, quantile, window, min_periods)` — causal q90 threshold
  (`threshold_h{h}`, shift-1), `deviation_breach_h{h}`, `breach_direction_h{h}`.
- `add_scaled_and_sides(frame, m1)` — display scaling `D_pred/filt_scaled` $=V\tanh(X/2)$ and
  expected `buy_pred/sell_pred`, `buy_filt/sell_filt` $=\Delta m_1e^{\hat A}\operatorname{logistic}(\pm\hat X)$
  (identities: buy−sell ≡ $\mu_D$, buy+sell ≡ expected volume).

### Diagnostics (§9)
- `_acf(x, lags)` — sample autocorrelation (no statsmodels).
- `residual_summary(df)` — standardized-residual & innovation moments/ACF.
- `activity_validation(df, m1)` — arrivals ratio $n/(\Delta e^{\hat A})$ and volume ratio
  $V/(\Delta m_1 e^{\hat A})$ summaries (should centre on 1).
- `directional_summary(df, p)` — $X$ std vs stationary sd, collapse/saturation flags,
  ACF($y$), corr($X^{pred},y$), sign accuracy.
- `attach_split(df, cfg)` — chronological `split` column (calibration/validation/test/rest).

### Plots (§10)
- `_gapless/_day_lines/_candles/_finish` — shared gapless bucket axis (session gaps skipped), day separators, OHLC drawing.
- `plot_legacy_vpin(df)` — twin-axis Close + legacy mean-OI VPIN + past-only CDF.
- `plot_price_state(df)` — OHLC | actual $\hat D$ alone | scaled model $\hat D$ alone (shared scale) | innovation z.
- `plot_horizon(df, h)` — OHLC+Close inline | actual $y$ vs `fc_h{h}` (+breach shading) | deviation vs ±q90 band. One figure per horizon.
- `plot_states(df)` — filtered X / A with 1-step predicted dashed.
- `plot_buy_sell(df)` — buy actual vs pred/filt; sell actual vs pred/filt (shared y-scale).

### Performance (§12)
- `_score_row(frame, pred_col, y_col, name)` — RMSE/bias/corr on finite pairs.
- `performance_table(frames, horizons)` — per series × split × horizon × kind
  (normalized: `fc_h` vs $y$; D-units: `fcD_h` vs $\hat D$), incl. `rmse_zero` baseline on identical rows.

---

## 4. Variables & DataFrames

| Variable | Grain | Key columns / contents |
|---|---|---|
| `trades_df` | 1 row = 1 trade | `ts` (UTC), `day`, `symbol`, `price`, `vol`, `trade_id` |
| `targets` / `targets_df` | 1 row = symbol × interval | `trades_per_bucket`, `volume_per_bucket` (day-1 derived, fixed) |
| `clocks[name]` | 1 row = 1 bucket | `bucket_start/end`, OHLC, `volume`, `n_trades`, `duration_seconds` (last−first trade) |
| `bvc_results[name]` | 1 bucket | + `return`, `sigma` (past-only), `buy/sell_volume`, `signed_imbalance` ∈[−1,1] |
| `legacy_results[name]` | 1 bucket | + `legacy_vpin`, `legacy_cdf` |
| `marks` | dict | `m1` (shares/trade), `m2` (shares²), `n`, skew/kurtosis |
| `model_frames[name]` | 1 bucket | + `D_hat` (shares), `dt` (min), `log_dt`, `y` via `signed_imbalance`, `volume_target`, `obs_valid` |
| `fit_frames[name]` | 1 bucket | filter outputs + `split` + forecasts/breaches/scaled/buy-sell (see §6–8) |
| `fit_params[name]` / `params` | dict per series | OU params + half-lives + nll + success (see §5) |
| `fit_starts[name]` | 1 row = 1 start | `start, nll, success`, all params per start |
| `demo`, `demo_scaled`, `demo_actual`, `demo_model` | 1 bucket (detailed series) | `demo` = `fit_frames[SERIES]`; actual = `D_hat/volume` only; model = scaled/forecast columns only |
| `perf` (performance table) | horizon × split × kind | `rmse, rmse_zero, bias, corr, n` |

Expected sizes (synthetic default, 15 days): `volume_1min` ≈ 375 buckets/day,
`volume_5min` ≈ 75/day, `volume_15min` ≈ 25/day (calendar exact; volume-clock counts vary
slightly with overshoot). Calibration rows at 5 days ≈ 1,875 / 375 / 125 respectively —
memorise these: they are why 15-min fits are fragile.

---

## 5. Model parameters — meaning and “what is good”

| Parameter | Meaning | Good | Bad / warning |
|---|---|---|---|
| $\bar X$ | Long-run directional logit | $\tanh(\bar X/2)$ ≈ empirical mean of $y$ (within ~0.05) | far from mean($y$): level misfit |
| $\kappa_X,\kappa_A$ | Mean-reversion rates (per minute) | half-life $\ln2/\kappa$ between ~1 bucket and ~1 day | HL < 1 bucket (within-interval churn) or ≈∞ (unit-root-like) |
| $\sigma_X,\sigma_A$ | Diffusion scales (per √min) | stationary sd $\sigma/\sqrt{2\kappa}$: sd($X$)≈0.2–1.5, sd($A$)≈0.2–1 | $\sigma_X\to0$ collapse (constant forecast) **or** huge $\sigma_X$+ huge $\kappa_X$ (saturation: $\tanh$ pegged at ±1) |
| $\rho$ | OU innovation correlation | stable across starts, $\lvert\rho\rvert\lesssim0.8$ | at ±0.995 transform bound |
| $\bar A$ | Long-run log activity | $\Delta m_1 e^{\bar A}\approx V^{target}$ (anchored: automatic if duration fit right) | volume ratio median far from 1 |
| $c_\Delta$ | Duration intercept | anchored: exactly $\log(V^{target}/m_1)$ (check printed value) | free mode: only $c_\Delta-\bar A$ identified — level drifts |
| $R_\Delta$ (`r_delta`) | Duration-error variance (log-min²) | duration-resid std ≈ $\sqrt{R_\Delta}$, ~0.3–0.7 | resid std ≫/≪ $\sqrt{R_\Delta}$ |
| $R_D$ | Extra BVC/measurement variance (shares²) | reported across a grid, never one point | $R_D=0$ trusted literally (coverage will fail) |

Rules of thumb that catch most pathologies before any forecast is trusted:
1. Stationary sd($X$) **and** $\hat X$ range: if $|\hat X|>4$ routinely, $\tanh$ is saturated — forecasts are ±1 coin flips.
2. Half-life vs bucket: HL$_X$ should exceed the bucket length by a lot to mean "pressure persists across buckets".
3. Starts agreement: if the 4 starts land in different basins (nll spread ≫ 1), you have a profile problem, not a point estimate.
4. Dimensional check: $\Delta\,m_1 e^{\hat A}$ (expected bucket volume) vs actual `volume` — median ratio near 1 (see `activity_validation`).

---

## 6. Filter/forecast variables — what to compare with what

- **Actuals:** `D_hat` (shares), `signed_imbalance`/`y_forecast_target` $=\hat D/V$ ∈[−1,1], `log_dt`, `buy/sell_volume`, `volume`, `n_trades`.
- **One-step theoretical:** `mu_D_pred/var_D_pred` (from predicted state, no current obs) — the genuine forecast pair for $\hat D$; `X_pred/A_pred` → `fc_h1` $=\tanh(X^{pred}/2)$.
- **Fitted (uses current obs — never forecast skill):** `mu_D_filt/var_D_filt`, `X/A_filt`, `D_filt_scaled`, `buy_filt/sell_filt`.
- **Residuals:** `residual_D` $=\hat D-\mu_D^{filt}$; `std_residual_D` scaled by $\sqrt{\mathrm{var\_D\_filt}}$;
  `innov_*_z` are whitened one-step errors (include state uncertainty) — check mean≈0, std≈1, ACF≈0.
- **Horizon:** `fc_h{h}` (normalized mean), `fcD_h{h}` (shares), `deviation(_D)_h{h}` (actual − forecast),
  `threshold_h{h}` (causal q90), `deviation_breach_h{h}`, and diffusion-only `sdD_h{h}` (interval $\text{fcD}\pm1.96\,\text{sdD}$).
- **Plug-in vs diffusion:** plug-in uses $\tanh(\mathbb E[X]/2)$; diffusion-integrated uses
  $E[\tanh(X/2)]$ under predictive $\mathcal N(m,P)$ — always ≤ plug-in in magnitude (Jensen shrinkage).
  The gap between them is itself a diagnostic of how much diffusion matters at that horizon.

---

## 7. Nested models M0–M4

| Model | $X$ | $A$ | $\rho$ |
|---|---|---|---|
| M0 | constant ($\sigma_X\!=\!10^{-6}$) | constant | 0 |
| M1 | OU | constant | 0 |
| M2 | constant | OU | 0 |
| M3 | OU | OU | 0 |
| M4 | OU | OU | free |

Report rule: the full model must beat M2 (activity-only) **and** the zero-forecast baseline
out-of-sample before directional dynamics are interpreted. In-sample nll improvements alone prove nothing.

---

## 8. Expected results on the synthetic default

With regime-drift synthetic trades you should expect, if the machinery is working:

- Bucket reconciliation: per symbol-day, Σ bucket `volume` = Σ trade `vol`, Σ `n_trades` = trade count (volume clock: overshoot ≤ largest trade).
- BVC: `buy_fraction` ∈[0,1], buy+sell = volume, first bucket/day exactly 0.5.
- Marks: $m_1\approx100$ (uniform 1–200: mean 100.5), $m_2\approx13{,}400$ (`Var` from $m_2-m_1^2$).
- Activity validation ratios median ≈ 0.9–1.1 (anchored); duration residuals roughly centred.
- Direction: regime drift every 30 min *should* give $X$ something to find at 1-min scale;
  at 5/15-min aggregation it may still wash out — that null result is informative, not a bug.
- Forecasts: plug-in and diffusion RMSEs within a few % of each other at h=1, diverging by h=15;
  diffusion coverage (h≥5, where `sdD` exists) closer to 95% than plug-in point forecasts suggest.
- Breach rates ≈10% **by construction** at every horizon — do not report as skill.

---

## 9. Pass/fail criteria (apply before believing any fit)

| Check | Pass | Fail signature seen in practice |
|---|---|---|
| Starts agree | nll spread ≲ 1, params close | σ$_X$ at 0 in one start, 200 in another |
| Stationary sd($X$) | 0.2–1.5, $\hat X$ mostly in (−3,3) | sd≈0 (collapse) or sd≈80 (saturation) |
| HL$_X$, HL$_A$ | ≥ ~1 bucket, ≤ ~1 day | HL$_X$ = 0.04–0.2 min inside 5/15-min buckets |
| Activity ratios | medians 0.9–1.1 | 0.15 (≈6.7× volume mismatch, free-$c_\Delta$ run) or ≫2 |
| Std residuals | std 0.8–1.2, ACF1 ≈ 0 | std 2.6–3.1, 53% beyond ±2σ (coverage 0.36–0.44) |
| Forecast skill | RMSE < zero baseline, corr > 0.1, OOS ≥ in-sample quality | RMSE > zero baseline, corr ≈ 0, sign acc ≈ 50% |
| Coverage (diffusion) | 85–98% per horizon | <80% ⇒ variance model wrong ($R_D$, $m_2$, or filter) |

---

## 10. Hypothesis experiments (§13) — how to read each

| Exp | Manipulation | Metric | Reading |
|---|---|---|---|
| H1 window | calibration 3/5/10/20d refits | σ$_X$, κ$_X$ path, nll | σ$_X$ stays at boundary as window grows ⇒ identification/specification failure, not sample size |
| H2 anchor | anchored vs free $c_\Delta$ | volume-ratio median | anchored ≈1 & free ≠1 ⇒ anchor fixes level (expected) |
| H3 diffusion | plug-in vs diffusion forecasts | RMSE + coverage per h | diffusion wins coverage, similar RMSE ⇒ variance was the gap; wins both ⇒ plug-in bias was material |
| H4 nested | M0–M4 refits | cal. nll (+OOS via §12 splits) | M2≈M4 ⇒ directional OU earns nothing on this data |
| H5 reset | reset_daily on/off (filter only) | full-sample quasi-nll | difference confined to day-start buckets ⇒ reset is minor (expected) |
| H6 recovery | simulate known σ$_X$=0.15, refit | estimated vs true | saturation/collapse on known truth ⇒ estimator/sample-size limit reached; interior recovery ⇒ empirical nulls are data features |

Fill the §14 conclusion stubs from these tables before promoting any hypothesis into `src/`.

---

## 11. Failure modes & troubleshooting

- **σ$_X\to0$**: directional variance unidentifiable at this aggregation/window. Check ACF($y$) first;
  profile quasi-nll over fixed σ$_X$ grid; lengthen window (H1); consider M2.
- **σ$_X$ huge + κ$_X$ huge**: $\tanh$ saturation. Bound/shrink σ$_X$, require HL$_X$ ≥ bucket; use diffusion-integrated forecasts.
- **Volume ratio ≠ 1**: anchor/$m_1$ mismatch — check `volume_target` units (shares), $m_1$ source, `dt` minutes vs seconds.
- **Coverage ≪ 95%**: $R_D=0$ too literal for BVC noise; grid $R_D$; check `var_D_pred` vs empirical squared residuals by decile.
- **$y_t$ piles at ±1**: BVC Φ-saturation, not model error per se — bounded-$y$ likelihood is the structural fix (outside this notebook).
- **Day-boundary artefacts**: first-bucket forecasts/breaches are stationary-mean placeholders; exclude or flag `is_first_bucket` rows in scoring.
- **Legacy vs VPIN-style confusion**: legacy = rolling *mean* of $|\hat D|/V$; VPIN-style = $\sum|\hat D|/\sum V$. Never label one with the other's name.

---

## 12. Relationship to the production pipeline

This notebook is a **hypothesis-testing prototype**: functions are deliberately
simple and self-contained, and several (diffusion-integrated forecasts, profile checks)
do not yet exist in `src/`. Promotion path for anything that survives §13:
port the single function → add unit tests (transition identities, anchor recovery,
forecast integration vs Monte Carlo) → wire into `pipeline.py` config → rerun the
combined notebook. Until then, treat all notebook-only results as exploratory.
