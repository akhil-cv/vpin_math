---
name: ou-poisson-volume-soi
description: Bootstrap a two-factor OU–Poisson–compound-Poisson model for signed trading volume and rolling volume SOI in an existing quantitative research repository. Reuse the host repository's data, BVC and configuration infrastructure; implement calibration, diagnostics, tests, simulations and notebooks without disrupting existing functionality.
---

# OU–Poisson–Compound-Poisson Volume SOI

## 1. Purpose

Implement a structural market-microstructure model that separates:

1. **Directional pressure:** the latent tendency of trading activity towards buying or selling.
2. **Total activity:** the latent intensity of trading arrivals.
3. **Signed volume:** the difference between buy and sell traded volume, generated through a compound-Poisson process.
4. **Rolling signed order-flow imbalance (SOI):** the primary empirical output.
5. **VPIN-style absolute volume imbalance:** a secondary output for comparison.

The implementation must be adaptable to an existing repository. It must not assume a particular directory structure, programming convention, market, data source, database, or operating environment.

The objective is to produce a reproducible research implementation with:

- A configurable data pipeline.
- A mathematically consistent structural model.
- Parameter calibration.
- Diagnostic and validation frameworks.
- Synthetic data generation and recovery tests.
- Out-of-sample evaluation.
- Two lightweight Jupyter notebooks.

The implementation should prioritise mathematical correctness, parameter identifiability, reproducibility and diagnostics over unnecessary model complexity.

---

# 2. Host repository integration

Before implementing anything, inspect the host repository's existing architecture and adapt to it.

Do not impose a predefined directory structure.

## 2.1 Detect existing infrastructure

Identify and reuse the following where available:

| Component | Required action |
|---|---|
| Data loaders | Reuse existing loaders and source adapters |
| Trade schema | Identify canonical timestamp, price, volume, symbol and trade identifier fields |
| Volume bucketing | Reuse existing fixed-volume bucket implementation |
| BVC | Reuse and validate existing Bulk Volume Classification |
| Volatility estimation | Reuse existing past-only volatility implementation |
| Configuration | Follow the repository's existing YAML/configuration conventions |
| Logging | Reuse existing logging and run-status conventions |
| Output persistence | Reuse existing Parquet, CSV, database or artifact conventions |
| Plotting | Reuse existing plotting utilities |
| Testing | Follow the existing test framework |
| Notebooks | Follow the repository's kernel and import conventions |

Do not duplicate functionality that already exists and is correct.

If an existing implementation does not satisfy the requirements of this skill, extend it through a backward-compatible interface.

## 2.2 Preserve existing functionality

- Do not overwrite existing models, pipelines or notebooks.
- Do not rename or remove existing public functions without a compatibility plan.
- Keep the new OU–Poisson implementation logically separate.
- Add new configuration without breaking existing configurations.
- Preserve existing data contracts wherever possible.
- Do not modify existing research outputs.
- Keep large market datasets and generated artifacts outside version control unless explicitly required.

The agent should make the smallest architectural changes necessary to implement the new methodology.

---

# 3. Statistical model

## 3.1 Latent state specification

Define the bivariate latent state:

\[
S_t=
\begin{bmatrix}
X_t\\
A_t
\end{bmatrix}
\]

where:

- \(X_t\): directional pressure.
- \(A_t\): log total trading activity.

Both factors follow correlated Ornstein–Uhlenbeck processes:

\[
dX_t=-\kappa_X(X_t-\bar X)dt+\sigma_XdW_t^X
\]

\[
dA_t=-\kappa_A(A_t-\bar A)dt+\sigma_AdW_t^A
\]

with:

\[
dW_t^XdW_t^A=\rho\,dt
\]

and:

\[
|\rho|<1.
\]

The directional factor and activity factor must remain distinct.

## 3.2 Buy and sell arrival intensities

Define the conditional buy probability:

\[
p_t=\operatorname{logistic}(X_t)
=\frac{1}{1+e^{-X_t}}.
\]

Total arrival intensity:

\[
\Lambda_t=e^{A_t}.
\]

Buy and sell arrival intensities:

\[
\lambda_t^+=e^{A_t}p_t
\]

\[
\lambda_t^-=e^{A_t}(1-p_t).
\]

This construction ensures:

\[
\lambda_t^++\lambda_t^-=e^{A_t}
\]

and:

\[
\log\left(\frac{\lambda_t^+}{\lambda_t^-}\right)=X_t.
\]

Conditional on the latent state over a deterministic interval \(\Delta\), assuming approximately constant intensity:

\[
N_t^+\sim Pois(\lambda_t^+\Delta)
\]

\[
N_t^-\sim Pois(\lambda_t^-\Delta).
\]

The two counts are conditionally independent.

Consequently:

\[
N_t^+-N_t^-
\]

has a Skellam distribution.

The Skellam result is a theoretical implication of the arrival model. Do not create an unnecessary independent Skellam calibration layer.

---

# 4. Compound-Poisson signed-volume model

## 4.1 Trade-size marks

Introduce positive random trade-size marks:

\[
M_i^+,\ M_i^->0.
\]

The initial model assumes a common iid mark distribution:

\[
M_i^+,M_i^-\sim G_M.
\]

Define the first two raw moments:

\[
m_1=E[M]
\]

\[
m_2=E[M^2].
\]

Do not confuse the second raw moment with the mark variance.

The common-mark assumption is a parsimonious starting point. It must be documented and tested where data permit.

## 4.2 Buy and sell volume

Define:

\[
V_t^+=\sum_{i=1}^{N_t^+}M_i^+
\]

\[
V_t^-=\sum_{i=1}^{N_t^-}M_i^-.
\]

Signed volume:

\[
D_t^V=V_t^+-V_t^-.
\]

Conditional expected signed volume:

\[
\boxed{
E[D_t^V\mid X_t,A_t]
=
\Delta e^{A_t}m_1\tanh(X_t/2)
}
\]

Conditional variance:

\[
\boxed{
Var(D_t^V\mid X_t,A_t)
=
\Delta e^{A_t}m_2
}
\]

These are the first two conditional moments of the compound-Poisson signed-volume process.

The signed-volume difference is generally compound Poisson, not Skellam. Skellam applies to the difference in arrival counts.

## 4.3 Gaussian moment-matched quasi-likelihood

For initial estimation, use:

\[
D_t^V\mid X_t,A_t
\overset{Q}{\sim}
N\left(
\Delta e^{A_t}m_1\tanh(X_t/2),
\Delta e^{A_t}m_2
\right).
\]

This is a Gaussian moment-matched quasi-likelihood.

It is not an exact compound-Poisson distribution.

The implementation must retain the compound-Poisson interpretation and use simulation to assess the adequacy of the Gaussian approximation.

---

# 5. BVC observation layer

The empirical data may not contain true aggressor-side trade labels.

Use the existing BVC implementation to estimate signed volume at the selected volume-bucket aggregation level.

For bucket \(j\):

- \(V_j\): total traded volume.
- \(r_j\): close-to-close bucket return.
- \(\hat\sigma_j\): past-only volatility estimate.

Standardised return:

\[
u_j=\frac{r_j}{\hat\sigma_j}.
\]

Normal BVC:

\[
\hat p_j=\Phi(u_j).
\]

Estimated buy volume:

\[
\hat V_j^+=V_j\hat p_j.
\]

Estimated sell volume:

\[
\hat V_j^-=V_j(1-\hat p_j).
\]

BVC signed volume:

\[
\boxed{
\hat D_j=\hat V_j^+-\hat V_j^-
=V_j[2\Phi(u_j)-1]
}
\]

The implementation should support:

- Normal CDF.
- Student-t CDF as a sensitivity alternative.
- Existing past-only volatility methods.
- Explicit first-bucket-of-day handling.
- Configurable volatility windows and bucket sizes.

The first bucket of each trading day has no previous bucket close. Use the repository's established neutral treatment or implement a 50/50 allocation and flag the observation.

### Important assumptions

BVC signed volume is an estimate, not observed true signed volume.

Do not describe BVC output as true buy/sell arrival counts.

Normality at a fixed 15-minute calendar interval does not establish Normality at a fixed-volume bucket horizon. Test standardised returns at the actual aggregation level used by BVC.

---

# 6. Observation and measurement model

The structural model produces true signed volume, whereas the empirical observation is BVC-estimated signed volume.

Use the working observation equation:

\[
\hat D_j=
\Delta_jm_1e^{A_j}\tanh(X_j/2)
+\epsilon_j^D
\]

with:

\[
Var(\epsilon_j^D\mid S_j)
=
\Delta_jm_2e^{A_j}+R_D.
\]

Here \(R_D\) represents additional BVC and measurement uncertainty.

It must not automatically be interpreted as an independently identified BVC classification-error variance.

For the baseline:

- Treat \(R_D\) as a fixed sensitivity parameter.
- Evaluate multiple plausible values.
- Do not freely estimate it without an identification argument.
- Document that BVC error may depend on returns, volatility and market activity.

## 6.1 Activity observation

Because the primary sampling scheme uses fixed-volume buckets, elapsed bucket duration provides an activity proxy.

A practical approximation is:

\[
\log\Delta_j=c_\Delta-A_j+\epsilon_j^\Delta
\]

where:

\[
\epsilon_j^\Delta\sim N(0,R_\Delta).
\]

This follows from the approximate inverse relationship between expected volume arrival rate and time required to accumulate a fixed volume.

It is not the exact likelihood of a volume-triggered stopping time.

The bucket duration is endogenous because the same arrivals and marks determine when the bucket ends.

Therefore, the duration equation must be explicitly labelled as an approximation.

Do not treat the fixed target bucket volume as an independent activity observation.

## 6.2 Joint working observation

Use:

\[
Y_j=
\begin{bmatrix}
\log\Delta_j\\
\hat D_j
\end{bmatrix}
\]

with working conditional mean:

\[
h(S_j)=
\begin{bmatrix}
c_\Delta-A_j\\
\Delta_jm_1e^{A_j}\tanh(X_j/2)
\end{bmatrix}.
\]

Initial working covariance:

\[
H_j=
\begin{bmatrix}
R_\Delta&0\\
0&\Delta_jm_2e^{A_j}+R_D
\end{bmatrix}.
\]

Start with diagonal observation-error covariance, but validate the assumption.

Use observed bucket duration in the initial quasi-likelihood as a practical approximation. Document the endogenous sampling limitation.

---

# 7. Exact OU discretisation

Implement exact irregular-time OU transitions.

For elapsed interval \(\Delta_j\):

\[
\rho_{X,j}=e^{-\kappa_X\Delta_j}
\]

\[
\rho_{A,j}=e^{-\kappa_A\Delta_j}.
\]

Transition covariance:

\[
Q_j=
\begin{bmatrix}
q_{XX,j}&q_{XA,j}\\
q_{XA,j}&q_{AA,j}
\end{bmatrix}
\]

where:

\[
q_{XX,j}=
\frac{\sigma_X^2}{2\kappa_X}
(1-e^{-2\kappa_X\Delta_j})
\]

\[
q_{AA,j}=
\frac{\sigma_A^2}{2\kappa_A}
(1-e^{-2\kappa_A\Delta_j})
\]

\[
q_{XA,j}=
\frac{\rho\sigma_X\sigma_A}
{\kappa_X+\kappa_A}
(1-e^{-(\kappa_X+\kappa_A)\Delta_j}).
\]

Requirements:

- Do not use Euler discretisation.
- Use numerically stable exponential calculations, including `expm1` where appropriate.
- Validate symmetry and positive semidefiniteness of \(Q_j\).
- Handle irregular bucket durations.
- Use a consistent time unit across all parameters.
- Report persistence half-lives:

\[
t_{1/2}=\frac{\log 2}{\kappa}.
\]

---

# 8. Calibration and parameter identification

The full parameter vector may include:

\[
\theta=
(
\bar X,\kappa_X,\sigma_X,
\bar A,\kappa_A,\sigma_A,
\rho,m_1,m_2,R_D,c_\Delta,R_\Delta
).
\]

Do not assume all parameters can be freely estimated from BVC data.

## 8.1 Trade-size moments

Estimate:

\[
m_1=E[M],\qquad m_2=E[M^2]
\]

from raw unsigned individual trade sizes, if available.

For the initial calibration:

- Estimate mark moments externally.
- Fix them during structural estimation.
- Report mark sample size and period.
- Report mean, raw second moment, variance and quantiles.
- Report skewness, kurtosis and large-trade concentration.
- Evaluate daily stability.
- Document any trimming or winsorisation.
- Do not infer buy/sell-specific mark distributions from unsigned volume.

If individual trade sizes are unavailable, introduce an explicit scale normalisation and document the resulting limitation.

## 8.2 Initial values

Use descriptive statistics and auxiliary estimates to initialise:

- Long-run directional pressure.
- Long-run activity.
- OU mean-reversion rates.
- OU diffusion parameters.
- State correlation.

Initial values are not final estimates.

Account for irregular observation intervals when estimating persistence.

## 8.3 Parameter transformations

Use transformations to enforce constraints:

\[
\kappa_X,\kappa_A,\sigma_X,\sigma_A>0
\]

\[
m_1,m_2,R_D,R_\Delta>0
\]

\[
\rho=\tanh(\xi).
\]

Use exponential or softplus transformations for positive parameters.

Enforce positive-definite covariance matrices.

## 8.4 Optimisation

The default optimiser should be:

**L-BFGS-B with multiple deterministic starting points.**

The likelihood is approximate because it integrates nonlinear latent states using an approximate filter.

Do not default to Newton–Raphson. Use Newton or trust-region refinement only after stable optima and reliable Hessians have been demonstrated.

Persist:

- Starting parameter values.
- Final parameters.
- Objective value.
- Convergence status.
- Gradient norm.
- Iterations.
- Failure reason.
- Hessian diagnostics where available.

---

# 9. Latent-state filtering

The observation equations are nonlinear.

A standard linear Kalman filter is not exact.

Implement a filtering interface that permits alternative methods.

Initial preference:

1. UKF Gaussian quasi-filter.
2. EKF benchmark.
3. Laplace approximation where appropriate.
4. Particle filter as a later benchmark if required.

The initial implementation should use a UKF with:

- Two-dimensional state.
- Exact irregular-time OU transition.
- Nonlinear observation function.
- Stable covariance calculations.
- Positive-definite covariance checks.
- Explicit missing-observation handling.
- Separate prediction and filtering outputs.
- Innovation and approximate likelihood calculations.

The filter's likelihood is a Gaussian quasi-likelihood, not an exact likelihood for the compound-Poisson process.

Do not implement a linear KF and describe it as an exact structural filter.

---

# 10. Rolling outputs

The primary output is rolling signed volume SOI:

\[
\boxed{
SOI_{t,W}
=
\frac{\sum_{j=t-W+1}^{t}\hat D_j}
{\sum_{j=t-W+1}^{t}V_j}
}
\]

The secondary output is VPIN-style absolute volume imbalance:

\[
\boxed{
VPIN_{t,W}
=
\frac{\sum_{j=t-W+1}^{t}|\hat D_j|}
{\sum_{j=t-W+1}^{t}V_j}
}
\]

These statistics are different:

- SOI allows positive and negative signed volume to cancel.
- VPIN-style imbalance accumulates absolute bucket imbalance.

Do not use:

\[
\left|\sum_j\hat D_j\right|
\]

as the VPIN numerator.

Provide configurable rolling windows and explicit handling of warm-up periods and trading-day boundaries.

Do not fit the structural model to overlapping rolling statistics.

The state model is fitted to non-overlapping bucket-level observations. Rolling SOI and VPIN are derived outputs.

---

# 11. Configuration bootstrap

Create a new YAML configuration following the host repository's existing conventions.

Do not assume an NSE, kdb+, IEX, CSV or Parquet data source.

The configuration should expose the following groups:

### Data
- Data source or loader identifier.
- Symbol/universe.
- Start and end dates.
- Session timezone.
- Session boundaries.
- Timestamp, price, volume and symbol columns.
- Any source-specific connection settings.

### Sampling
- Volume-bucket target.
- Target derivation method.
- Overshoot policy.
- Partial-bucket policy.
- Trading-day reset behaviour.

### BVC
- Normal or Student-t CDF.
- Volatility estimator.
- Volatility window.
- Minimum observations.
- Past-only volatility requirement.
- First-bucket policy.
- Return definition.

### Marks
- Common mark distribution.
- Moment estimation source.
- First and second raw moments.
- Trimming/winsorisation policy.

### Model
- Correlated bivariate OU.
- Conditional independent Poisson arrivals.
- Common positive compound-Poisson marks.
- Gaussian moment-matched QML.
- Activity observation specification.
- UKF/EKF selection.
- Optimiser.
- Multi-start count.
- Random seed.
- Initial parameter values.
- Time unit.

### Calibration split
- Calibration days.
- Validation days.
- Test days.
- Fixed-parameter OOS behaviour.

### Rolling outputs
- Window sizes.
- Minimum observations.
- Daily reset policy.

### Diagnostics
- ACF lags.
- Simulation paths.
- Bootstrap replications.
- Block-bootstrap unit.
- Bucket-size sensitivity.
- BVC distribution sensitivity.
- Measurement variance sensitivity.

### Outputs
- Output root.
- Intermediate-data persistence.
- Plot persistence.
- Parameter persistence.
- Filter-state persistence.
- Simulation persistence.

All required configuration values must be validated. Resolve data-derived values automatically only when the derivation is explicit; otherwise fail with an actionable message.

---

# 12. Required source modules and reusable functions

Adapt module names to the host repository.

Keep mathematical functions, estimation, diagnostics and orchestration separate.

Required logical components:

| Component | Responsibility |
|---|---|
| Configuration | Typed configuration and validation |
| OU states | Exact transitions and state simulation |
| Arrivals | Logistic probability and buy/sell intensities |
| Marks | Empirical trade-size moments |
| Compound Poisson | Signed-volume moments and simulation |
| Observation | BVC proxy and QML observation equations |
| Filter | UKF prediction/update and approximate likelihood |
| Estimation | Parameter transformations and L-BFGS-B |
| Simulation | Full latent-state/arrival/mark simulation |
| Diagnostics | Residual, state, activity, rolling and OOS checks |
| Pipeline | End-to-end execution and artifact writing |

Expose reusable functions equivalent to:

```python
logistic_stable(x)

ou_transition(dt, params)

arrival_intensities(X, A)

compound_poisson_signed_volume_moments(
    X, A, dt, m1, m2
)

bvc_signed_volume(buckets, config)

rolling_soi(frame, window, reset_daily=True)

rolling_vpin_style(frame, window, reset_daily=True)

fit_ou_poisson_qml(model_frame, config)

run_model_diagnostics(result, config)
```

Use the host repository's established naming and import conventions.

---

# 13. Notebook requirements

Create exactly two primary notebooks.

Production logic must remain in reusable source modules.

## Notebook 1: Calibration

Suggested filename:

`ou_poisson_phase1_calibrate.ipynb`

Purpose: data preparation, BVC, mark moments and structural parameter calibration.

Required sections:

1. Research objective and model specification.
2. Imports and project setup.
3. Load and validate configuration.
4. Load canonical trade data using the existing loader.
5. Display data summary and integrity checks.
6. Construct fixed-volume buckets.
7. Inspect bucket duration, volume and overshoot.
8. Compute BVC signed volume.
9. Compare Normal and Student-t BVC if configured.
10. Inspect standardised volume-bucket returns.
11. Estimate trade-size mark moments.
12. Construct rolling SOI and VPIN-style outputs.
13. Initialise and calibrate the OU–Poisson model.
14. Display parameter estimates and optimiser convergence.
15. Save model outputs and reproducibility manifest.

The notebook should be concise and call source functions.

## Notebook 2: Diagnostics

Suggested filename:

`ou_poisson_phase2_diagnostics.ipynb`

Purpose: independent model validation and research interpretation.

It should load saved calibration artifacts and should not require access to the original database if the saved artifacts are sufficient.

Required sections:

1. Load calibration results and manifest.
2. Reconstruct rolling SOI and VPIN-style measures.
3. Plot price, volume and signed BVC volume.
4. Plot rolling SOI and VPIN-style imbalance.
5. Plot filtered directional state \(X_t\).
6. Plot filtered activity state \(A_t\).
7. Compare observed and fitted signed volume.
8. Inspect standardised residuals.
9. Plot residual histogram and QQ plot.
10. Examine residual ACF and Ljung–Box diagnostics.
11. Inspect state innovations.
12. Examine activity/duration fit.
13. Compare simulated and empirical statistics.
14. Run robustness analyses.
15. Evaluate out-of-sample performance.
16. Export figures and diagnostic tables.
17. Summarise model adequacy and unresolved limitations.

Both notebooks must:

- Use project-relative paths.
- Set deterministic random seeds.
- Avoid hardcoded machine-specific paths.
- Avoid duplicating production functions.
- Keep outputs readable.
- Preserve warnings.
- Validate as notebooks.
- Support restart-and-run-all on a synthetic dataset.

---

# 14. Diagnostics and validation

Diagnostics are mandatory, not optional additions.

Produce structured result tables and figures.

## 14.1 Data integrity

Validate:

- Timestamp ordering.
- Timezone consistency.
- Trading-day boundaries.
- Duplicate trade identifiers.
- Invalid prices and volumes.
- Missing values.
- Trade-to-bucket reconciliation.
- Total-volume reconciliation.
- Bucket target overshoot.
- Partial bucket handling.
- Positive bucket durations.

## 14.2 BVC diagnostics

Evaluate:

- Standardised-return mean and variance.
- Skewness and excess kurtosis.
- Normal and Student-t QQ plots.
- Tail quantiles.
- BVC allocation bounds.
- Buy/sell volume conservation.
- First-bucket neutrality.
- Volatility leakage.
- BVC fraction saturation.
- Sensitivity to volatility windows.
- Sensitivity to CDF choice.

If independently classified trade-side data exist, compare BVC estimates against that benchmark.

If not, explicitly state that classification accuracy cannot be directly validated.

## 14.3 Mark diagnostics

Evaluate:

- Trade-size distribution.
- First and second raw moments.
- Variance.
- Skewness and kurtosis.
- Extreme trade-size concentration.
- Daily stability.
- Sensitivity to documented trimming or winsorisation.

## 14.4 OU and parameter diagnostics

Evaluate:

- Multi-start convergence.
- Parameter stability.
- Optimiser gradient norms.
- Hessian condition number.
- Boundary solutions.
- Positive definiteness of covariance matrices.
- State half-lives.
- Filtered state paths.
- Smoothed state paths, if available.
- State innovation distribution.
- State innovation autocorrelation.

Do not report unreliable standard errors as definitive.

## 14.5 Signed-volume residual diagnostics

Define:

\[
e_j=
\frac{\hat D_j-\hat\mu_{D,j}}
{\sqrt{\hat v_{D,j}}}.
\]

Evaluate:

- Residual mean and variance.
- Histogram and QQ plot.
- Skewness and kurtosis.
- ACF and Ljung–Box.
- Dependence on activity.
- Dependence on directional pressure.
- Dependence on bucket duration.
- Dependence on returns and volatility.
- Conditional variance calibration.
- Day-wise residual behaviour.

Persistent residual structure indicates misspecification or unmodelled dependence.

## 14.6 Activity diagnostics

Compare actual bucket duration with model-implied activity.

Evaluate:

- Observed versus fitted duration.
- Duration residual distribution.
- Residual ACF.
- Activity decile calibration.
- Day-wise stability.

Remember that the duration equation is an approximation to an endogenous stopping-time process.

## 14.7 Rolling SOI diagnostics

Evaluate:

- Distribution.
- Quantiles.
- ACF.
- Persistence.
- Window sensitivity.
- Daily behaviour.
- Simulated versus empirical statistics.

Explicitly distinguish directional cancellation in SOI from accumulated absolute imbalance in VPIN-style statistics.

## 14.8 Simulation recovery

Implement a synthetic experiment:

1. Specify known OU parameters.
2. Simulate correlated OU state paths.
3. Simulate conditional independent buy/sell Poisson arrivals.
4. Simulate positive trade-size marks.
5. Construct compound-Poisson signed volume.
6. Generate corresponding observations.
7. Fit the same model used for empirical data.
8. Compare estimated and true parameters.

Report:

- Bias.
- RMSE.
- Parameter correlations.
- Confidence interval coverage where applicable.
- Convergence rate.
- Failure rate.

Start with clean observations before adding measurement noise and volume-clock endogeneity.

Do not demand recovery of parameters that are mathematically weakly identified.

## 14.9 Out-of-sample validation

Use chronological trading-day splits.

The baseline must:

- Calibrate parameters on the calibration sample.
- Hold parameters fixed during OOS filtering.
- Evaluate validation and test periods separately.
- Report OOS quasi-likelihood or innovation diagnostics.
- Compare against simpler model specifications.
- Examine performance across activity and volatility regimes.

Never use random row-level splits for time-series validation.

---

# 15. Nested model comparison

Implement model complexity incrementally:

| Model | Specification |
|---|---|
| M0 | Constant directional and activity states |
| M1 | OU directional state, constant activity |
| M2 | Constant directional state, OU activity |
| M3 | Independent OU directional and activity factors |
| M4 | Correlated bivariate OU factors |

The full model must demonstrate value over simpler alternatives.

Also assess:

- Normal versus Student-t BVC.
- Alternative volume-bucket targets.
- Measurement variance sensitivity.
- Mark-moment sensitivity.
- UKF versus EKF/Laplace where available.

Do not add separate buy/sell mark distributions without credible data supporting that extension.

---

# 16. Reproducible outputs

Use the host repository's established artifact conventions.

Persist enough information to reproduce and independently inspect a run:

- Resolved configuration.
- Data summary.
- Volume buckets.
- BVC bucket observations.
- Mark moments.
- Model parameters.
- Optimiser starts and convergence.
- Filtered states.
- Innovations and residuals.
- Rolling SOI.
- VPIN-style imbalance.
- Diagnostic tables.
- Diagnostic figures.
- Simulation summaries.
- Out-of-sample results.
- Run manifest.

The manifest should include:

- Git commit.
- Configuration hash.
- Random seed.
- Package versions.
- Data period.
- Symbol/universe.
- Execution timestamp.
- Run status.

Do not commit large raw datasets or generated result bundles by default.

---

# 17. Testing requirements

Implement tests for:

1. Exact OU transition at fixed intervals.
2. Exact OU transition at irregular intervals.
3. Transition covariance symmetry and PSD.
4. Small-\(\kappa\Delta\) numerical stability.
5. Arrival intensity identities.
6. Compound-Poisson conditional mean and variance against Monte Carlo.
7. BVC allocation bounds and volume conservation.
8. First-bucket neutral handling.
9. Past-only volatility leakage.
10. Hand-computed rolling SOI.
11. Hand-computed VPIN-style imbalance.
12. Difference between \(\sum|D_j|\) and \(|\sum D_j|\).
13. Parameter transformation constraints.
14. UKF numerical stability.
15. Synthetic parameter recovery.
16. End-to-end synthetic data pipeline.
17. Preservation of existing repository functionality.

No unit test should require a live database or external market-data connection.

---

# 18. Implementation sequence

Follow this order.

### Phase A — Infrastructure integration

- Identify existing loaders and canonical schema.
- Reuse existing volume bucketing and BVC.
- Establish configuration and output conventions.
- Preserve existing functionality.

### Phase B — Mathematical foundations

- Implement exact OU transitions.
- Implement arrival intensities.
- Implement compound-Poisson moments.
- Implement rolling SOI and VPIN-style calculations.
- Unit test all deterministic functions.

### Phase C — Data and observation layer

- Construct volume buckets.
- Generate BVC signed volume.
- Estimate trade-size moments.
- Implement observation equations.
- Validate data integrity and assumptions.

### Phase D — Calibration

- Implement UKF.
- Implement approximate likelihood.
- Implement parameter transformations.
- Implement multi-start L-BFGS-B.
- Validate using synthetic data.

### Phase E — Diagnostics and simulation

- Implement residual diagnostics.
- Implement state diagnostics.
- Implement activity diagnostics.
- Implement rolling SOI diagnostics.
- Implement synthetic recovery.
- Implement nested model comparison.

### Phase F — Notebooks and outputs

- Create calibration notebook.
- Create diagnostics notebook.
- Ensure notebooks use reusable source functions.
- Save reproducible artifacts.
- Validate restart-and-run-all.

### Phase G — Final verification

- Run unit tests.
- Run synthetic end-to-end pipeline.
- Run existing repository smoke tests.
- Verify backward compatibility.
- Document limitations and unresolved identification questions.

---

# 19. Acceptance criteria

Implementation is complete only when:

- [ ] Existing infrastructure is reused appropriately.
- [ ] Existing repository functionality is preserved.
- [ ] OU–Poisson model is implemented separately.
- [ ] Exact irregular-time OU transitions are tested.
- [ ] Compound-Poisson moments are validated by simulation.
- [ ] Mark moments have a defensible source or scale normalisation.
- [ ] BVC observations are explicitly treated as estimates.
- [ ] QML/UKF calibration works on synthetic data.
- [ ] L-BFGS-B multi-start results are persisted.
- [ ] Identifiability limitations are documented.
- [ ] Data, BVC, state and residual diagnostics are available.
- [ ] Rolling SOI and VPIN-style calculations are independently validated.
- [ ] Synthetic recovery is completed.
- [ ] OOS evaluation uses chronological splits.
- [ ] Calibration notebook exists.
- [ ] Diagnostics notebook exists.
- [ ] Both notebooks call reusable source functions.
- [ ] Configuration is validated and reproducible.
- [ ] Existing tests and smoke tests pass.
- [ ] Final implementation report identifies completed work and limitations.

---

# 20. Scientific limitations

The agent must preserve these distinctions in code, documentation, plots and research conclusions:

1. Skellam describes signed arrival-count differences, not signed volume differences.
2. Signed volume follows a compound-Poisson construction under the mark model.
3. Gaussian moment matching is an estimation approximation, not an exact distributional identity.
4. BVC signed volume is an estimated proxy, not true aggressor-side volume.
5. BVC measurement error may be systematic and state-dependent.
6. Unsigned trade sizes do not establish equality of buy/sell mark distributions.
7. Volume-bucket durations are endogenous stopping times.
8. The duration observation equation is an approximation.
9. BVC-only observations do not guarantee identification of arrival intensity separately from measurement error.
10. Rolling SOI and VPIN windows overlap and are mechanically dependent.
11. High imbalance is not by itself evidence of informed trading, toxicity or causal price impact.

**Implementation principle:** Prefer a smaller, identifiable, validated model over a more elaborate specification whose parameters cannot be reliably estimated.
