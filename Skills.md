---
name: vpin-math-ou-poisson
description: Methodology contract for the vpin_math OU-Poisson compound-Poisson QML pipeline (signed volume, rolling SOI/VPIN-style, UKF calibration, diagnostics). Read with requirement.md before editing.
---

# vpin_math — Agent Skill (summary contract)

## Non-negotiable principles

1. BVC signed volume is an **estimate**, never true aggressor flow. Never
   relabel `buy_volume`/`sell_volume` as observed buyer/seller-initiated volume.
2. The Gaussian observation is a **moment-matched quasi-likelihood**, not the
   exact compound-Poisson distribution. Skellam applies to the signed
   *arrival-count* difference, not signed volume.
3. $m_2$ is the raw second moment $E[M^2]$, not the mark variance
   ($\mathrm{Var}(M)=m_2-m_1^2$). Estimate $m_1,m_2$ from raw unsigned trade
   sizes and **fix** them during structural estimation; do not claim buy/sell
   mark equality is established by unsigned data.
4. $R_D$ (extra BVC/measurement variance) is a **fixed sensitivity parameter**.
   Do not freely estimate it without an identification argument; report grids.
5. Bucket duration is an endogenous stopping time. The
   $\log\Delta_j = c_\Delta - A_j + \epsilon_j$ equation is an approximation;
   observed $\Delta_j$ enters the working QML as a practical shortcut.
6. Fit the structural model to **non-overlapping bucket-level** observations
   only. Rolling SOI/VPIN are derived ex-post; overlapping windows are
   mechanically dependent.
7. Past-only volatility for BVC; first bucket of a symbol-day is neutral
   (50/50) and flagged. Warm-up rolling values stay NaN, never zero-filled.
8. Calibrate once on the calibration window, then filter with fixed
   parameters. Chronological day splits only — never random row splits.
9. Exact OU transitions only (no Euler); one time unit everywhere
   (`model.time_unit`, default minutes); report half-lives.
10. A linear Kalman filter is not the structural filter. Default is UKF;
    EKF is a benchmark. Missing observations are prediction-only steps.

## Locked design choices (2026-12-25)

- Standalone copy/adapt of VPIN_Latent `data.py`/`clocks.py`/`bvc.py`
  (flat `src/`, no sibling-repo imports). Keep NSE kdb (localhost:5002,
  `git-3.12` kernel with `pykx`) and file loaders.
- Model series default: fixed-volume clock only
  (`volume_1min/5min/15min`); all clocks are still built selectable via
  `model.series`.
- `dt` = elapsed time between successive bucket ends **within** a
  symbol-day; first bucket uses its own duration and is flagged; the
  filter resets to the stationary distribution each day (no overnight dt).
- Exactly two notebooks (Phase 1 calibrate / Phase 2 diagnostics), mirroring
  VPIN_Latent's phase split. Notebooks call `src/` functions at stage
  granularity with plainly named variables (`trades_df`, `bvc_results`,
  `model_frames`, `fit_results`) and a single edit-point setup cell.
  Phase 2 must run from Phase-1 artifacts alone (no kdb).
- Raw signed volume for the model is `D_hat = buy_volume - sell_volume`;
  `bvc.py`'s `signed_imbalance` is normalised by volume — do not feed it
  to the structural model.
- Default `c_delta_mode="anchored"`: $c_\Delta=\log(V^{target}/m_1)$ is fixed
  from the bucket target (never a $V_j$ likelihood term — that would
  double-count the fixed-volume construction). `free` mode is the legacy
  variant. Validate activity physically via `activity_validation`
  ($n_{trades}/(\Delta e^{\hat A})$ and $V_j/(\Delta m_1 e^{\hat A})\approx1$).
  Block forecasts exist in both units: normalized `fc_h{h}` and D-unit
  `fcD_h{h}` (both states propagated; realized-$\Delta$ pseudo-forecasts).

## Model (canonical formulas)

- $p_t=\operatorname{logistic}(X_t)$, $\lambda^\pm_t=e^{A_t}p_t^{\pm}$
  (with $1-p_t$ for sell); $\log(\lambda^+/\lambda^-)=X_t$.
- $E[D^V\mid X,A]=\Delta e^{A} m_1 \tanh(X/2)$;
  $\operatorname{Var}(D^V\mid X,A)=\Delta e^{A} m_2$.
- Observation mean $h(S)=[c_\Delta-A,\ \Delta m_1 e^{A}\tanh(X/2)]$,
  covariance $\operatorname{diag}(R_\Delta,\ \Delta m_2 e^{A}+R_D)$.
- Exact OU: $\phi_{X}=e^{-\kappa_X\Delta}$ etc.;
  $q_{XA}=\frac{\rho\sigma_X\sigma_A}{\kappa_X+\kappa_A}
  (1-e^{-(\kappa_X+\kappa_A)\Delta})$ (use `-expm1`).
- Nested models M0 (constant) → M1 (OU X) → M2 (OU A) → M3 (independent)
  → M4 (correlated). Full model must beat simpler ones on calibration
  quasi-nll / OOS before being interpreted.

## Outputs & interpretation language

| Term | Correct interpretation |
|---|---|
| `D_hat` | BVC-estimated signed volume (raw units) |
| `soi_W` | Rolling $\sum\hat D_j/\sum V_j$; signs cancel |
| `vpin_style_W` | Rolling $\sum|\hat D_j|/\sum V_j$; absolute imbalance accumulates |
| `X_filt` / `A_filt` | Filtered directional pressure / log activity (use current obs) |
| `mu_D_pred` | One-step-ahead predicted signed-volume mean (no current obs) |
| `std_residual_D` | $(\hat D-\hat\mu^{filt}_D)/\sqrt{\hat v^{filt}_D}$ diagnostic |
| `filter_nll` | Gaussian quasi-nll contribution (approximation, not exact likelihood) |

High SOI/VPIN-style values are descriptive imbalance statistics, not proof
of informed trading, toxicity, or causal price impact.

## Change control

- Do not rename/remove public `src/` functions without updating both
  notebooks and the CLI (`src/run.py`, `pipeline.run_pipeline`).
- Keep production logic out of notebooks; keep parameters in YAML config
  (deepcopy `EXAMPLE_CONFIG` in notebooks, never shallow-copy).
- Preserve existing-file behaviour in copied modules (`data/clocks/bvc`)
  unless the requirement demands a change; document any divergence here.
- Distinguish implemented-and-tested from implemented-only and from
  proposed extensions (e.g. particle filter, separate buy/sell marks,
  buy/sell-specific mark distributions) — never present proposals as done.
