# Model Review — OU–Poisson Compound-Poisson QML (vpin_math)

**Question under review:** Is the two-factor OU–Poisson model a good choice for
bucket-level BVC signed volume, do its latent states have predictive content,
are its deviation ("toxicity") indicators valid, and are its forecasts full
predictive distributions or conditional means?

**Evidence base:** the executed run saved in `ou_poisson_v2.ipynb`
(HDFCBANK; modelled series `volume_1min/5min/15min`; calibration on the first
5 trading days; anchored activity spec $c_\Delta=\log(V^{target}/m_1)$ fixed).
Every number below is taken from that notebook's printed cell outputs
(parameters table, forecast scores, diagnostics levels L1–L5, OOS summary).
Where the earlier RELIANCE run differs instructively, it is noted.

**Verdict in one paragraph:** The *activity* half of the model validates —
anchoring gives physically sensible arrival/volume ratios. The *directional*
half does not: in this run $\sigma_X$ explodes to saturation ($\tanh(\hat X/2)\approx\pm1$
coin flips), one-step normalized forecasts are **worse than predicting zero at
every horizon and split**, sign accuracy is ≈51%, and predictive intervals
cover only 36–44% (nominal 95%). The predecessor RELIANCE fit showed the
opposite boundary ($\sigma_X\approx0$, constant $X$) — the same identification
fragility at both extremes. The deviation-breach flags are, by construction,
"top-decile |deviation|" markers with no demonstrated directional or economic
content in this sample. And all h>1 forecasts are **conditional-mean paths
only** — the OU diffusion term is dropped, not propagated (Section 6).

---

## 1. How to review this model — checklist

### 1.1 Identification and calibration stability
- [ ] Which parameters are free, which fixed externally? (Here: $m_1,m_2$ from
  trade-size marks; $c_\Delta$ anchored; $R_D$ fixed at 0; $R_\Delta$ estimated.)
- [ ] Multi-start spread: do all starts land in the same basin?
  *v2 (volume_1min): yes — 4 starts, nll 24789.219 ± 0.00002, identical params.*
- [ ] Parameters at bounds: $\sigma_X$ → 0 (earlier RELIANCE fit: 4.4e-09) or
  $\sigma_X$ → 220 with $\kappa_X$ large (this run, volume_5min) are both
  symptoms of the same weak identification — treat either as a stop-and-check.
- [ ] Half-lives vs bucket length: $X$ half-life 0.19 min inside a 5-min bucket
  means the state decorrelates *within* one observation interval — economically
  meaningless as "directional pressure" at this aggregation.
- [ ] Calibration sample size per series reported (v2: 434 / 2,112 / 147 obs).
  147 observations for a 9-parameter filter is not a calibration, it's a suggestion.

### 1.2 State diagnostics (levels L1–L2), before any forecast claim
- [ ] Activity: duration residuals ≈ N(0,·)? Arrivals/volume ratios ≈ 1?
- [ ] Direction: distribution of $X^{filt}$ vs stationary distribution;
  collapse/saturation flags; ACF of $X^{filt}$ **and of $y_t$ itself**
  (if ACF1($y$)≈0, no filter can manufacture persistence).

### 1.3 Distributional fit (L4)
- [ ] Standardized residuals: mean ≈ 0, std ≈ 1, ACF ≈ 0, tails ≈ Gaussian.
- [ ] Coverage: does $\hat\mu \pm 1.96\hat\sigma$ actually cover ~95% OOS?
- [ ] Pseudo-R² of the conditional mean vs the unconditional mean.

### 1.4 Forecast skill vs baselines (the only honest test)
- [ ] RMSE/MAE/bias/corr per horizon × split against **zero** and
  **constant-mean** baselines on identical rows. Beating training fit is not skill.
- [ ] OOS degradation: quasi-nll and scores from calibration → validation → test.

### 1.5 Complexity payoff
- [ ] Nested ladder M0 (constant) → M1 → M2 → M3 → M4 on calibration **and** OOS.
  If M2 ≈ M4, the directional OU is not earning its parameters.

### 1.6 Economic validity of flags
- [ ] Any derived "toxicity"/breach flag must pass an *enrichment test*
  (Section 5) before the name is used. By-construction rates prove nothing.

### 1.7 Simulation recovery (identifiability floor)
- [ ] Simulate with known params at the same $n$, bucketing, and settings;
  refit. If the estimator collapses/saturates on data where the truth is
  interior, sample-size/settings — not the market — are the binding constraint.

---

## 2. What the v2 run actually fitted

| Series | $\bar X$ | $\kappa_X$ | $\sigma_X$ | HL$_X$ (min) | $\bar A$ | $\kappa_A$ | $\sigma_A$ | HL$_A$ | $\rho$ | $c_\Delta$ | $R_\Delta$ | Calib nll (n) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| volume_5min | 0.033 | 3.565 | **219.5** | 0.19 | 4.96 | 0.058 | 0.231 | 12.0 | 0.332 | 7.395 | 0.275 | 5768.7 (434) |
| volume_1min | 0.008 | 0.033 | 0.039 | 21.3 | 6.56 | 0.097 | 0.373 | 7.2 | −0.219 | 5.786 | 0.392 | 24789.2 (2112) |
| volume_15min | 0.345 | 17.24 | **8.66** | 0.04 | 5.62 | 0.026 | 0.162 | 26.6 | −0.414 | 8.494 | 0.157 | 2056.7 (147) |

Stationary sd of $X$ for volume_5min is $\sigma_X/\sqrt{2\kappa_X}\approx82$;
filtered $X$ std ratios are 0.51–0.62 of that. In other words $X_t$ lives at
$|X|\gg1$ most of the time and $\tanh(X_t/2)\approx\pm1$: the "directional
state" has degenerated into a sign flipper. Contrast volume_1min, whose
parameters are interior and whose four starts agree to 5 decimal places —
proof the machinery *can* behave, and that 5/15-min results are data/
identification failures, not code failures.

---

## 3. Do the states have good predictability? (by level)

### L1 Activity — **adequate** (the model's working half)
- Arrivals ratio $n/(\Delta e^{\hat A})$ medians: 1.37 / 0.98 / 1.30 / 1.27
  (cal/val/test/rest); volume ratios 1.17–1.23. The anchor is doing its job:
  $\hat A$ is within ~25% of physical arrival rates (vs ~6.7× off in the
  earlier free-$c_\Delta$ RELIANCE fit).
- Duration residuals: mean −0.23…−0.31 (model over-predicts $\log\Delta$ by
  ~0.25), std 0.35–0.56, skew ≈ −2. Biased and left-tailed, but the right
  order of magnitude — activity is identified mainly by durations here.

### L2 Directional pressure — **no predictability**
- corr($X^{pred}_t, y_t$): +0.012 / −0.030 / −0.018 / +0.023 (cal/val/test/rest).
- Sign accuracy of $X^{pred}$: 50.3% / 50.3% / 52.8% / 52.1% — a coin flip.
- ACF1 of $y_t$ itself: −0.025 / −0.048 / −0.035 / +0.019 ≈ 0. **There is no
  bucket-level persistence in BVC normalized imbalance to forecast.**
- corr($X^{filt},y$) = 0.73–0.89 looks impressive and means nothing predictive:
  the filtered state uses bucket $t$'s own observation.

### L3 Buy/sell volumes — **no predictive skill, systematic bias**
- Predicted buy/sell corr ≈ 0 (−0.11…+0.01); both sides biased by
  +6,000…+9,900 shares (actual − predicted) in every split.
- Filtered corr 0.55–0.78 is contemporaneous fit, not prediction.

### L4 Imbalance — **worse than predicting zero**
- Normalized RMSE beats neither baseline anywhere: h=1 RMSE 0.61/0.77/0.69/0.75
  vs zero-baseline 0.55/0.54/0.55/0.56; h=5 and h=15 similarly ≥ baseline.
  Corr ≈ 0 at all horizons (sometimes negative).
- D-unit: h=1 corr 0.002; h=5/15 corr NaN (forecasts effectively constant).
- Pseudo-R²: −0.07 (calibration), **−3.04** (validation), −2.76 (rest).
- Coverage95: **0.36–0.44** (nominal 0.95). Standardized-residual std 2.6–3.1;
  53–57% of |residuals| exceed 2σ (nominal ~5%). The Gaussian CP variance
  $\Delta m_2 e^A$ with $R_D=0$ understates BVC noise by a factor ~3 in sd.
- OOS quasi-nll degrades monotonically: 13.29 → 13.98 → 14.51.

### L5 Rolling SOI / VPIN-style — **levels yes, fluctuations no**
- Model SOI (from *filtered* scaled $\hat D$) corr with actual SOI-50:
  0.80 / 0.52 / 0.75 / 0.57 — co-movement of a contemporaneous roll-up, **not a forecast**.
- Model VPIN-style corr is **negative** (−0.39 rest, −0.77 validation) even
  though levels match (~0.45). No predictive content for fluctuations.

**Summary:** activity is identified and roughly calibrated; direction, buy/sell
split, imbalance, and rolling fluctuations have no demonstrated out-of-sample
predictive content in this run.

---

## 4. Is the modelling choice good?

**Keep:** the two-factor structure with the anchored duration equation
($c_\Delta=\log(V^{target}/m_1)$ fixed, no $V_j$ likelihood term), the
exact-OU/UKF machinery, chronological OOS discipline, and the nested ladder.
Activity/duration/variance scaling is a coherent, validated use.

**Not supported as specified:** a latent OU *directional* state driven by
bucket-level BVC signed volume under a Gaussian quasi-likelihood on raw
$\hat D$. Three compounding problems:
1. **BVC saturation:** $y_t=\hat D_t/V_t=(2\Phi(z_t)-1)$ piles near ±1;
   a Gaussian mean $\tanh(X/2)$ cannot represent that conditional distribution,
   and $\sigma_X$ responds by saturating (this run) or collapsing (RELIANCE run).
2. **No persistence to capture:** ACF1($y$)$\approx$0 at bucket level —
   the directional OU is fitting noise allocation, not signal.
3. **Variance misspecification:** with $R_D=0$ the CP variance understates
   BVC noise ~3× in sd; the filter then either ignores observations
   ($P_{XX}\to0$) or chases them ($P_{XX}$ huge), depending on starting basin.

**Ranked alternatives to try before abandoning the framework:**
1. **M2 baseline everywhere:** constant-$X$ + OU activity; require M4 to beat
   it OOS (not just in-sample) before interpreting $X_t$ dynamics.
2. **Bounded imbalance likelihood:** model $y_t\in[-1,1]$ directly
   (scaled-beta / truncated-normal / logit-normal QML) so saturation is in
   the model, not fought by it.
3. **Diffusion-integrated forecasts** (Section 6) — mandatory if $\sigma_X$ is
   allowed to be large; plug-in $\tanh(\mathbb E[X]/2)$ is never the predictive mean.
4. **Longer calibration + shrinkage:** 20+ days, bounds/priors on
   $\sigma_X,\kappa_X$ keeping half-lives ≥ bucket length; profile $\sigma_X$.
5. **Aggregate-then-model:** test whether direction emerges at rolling
   SOI-50 horizon (where ACF is mechanical-looking but economics may live)
   rather than bucket level — with overlap-aware null benchmarks.

---

## 5. Are the "toxicity" indicators valid?

**Definition (as implemented):** `deviation_breach_h{h}` $=|\,y_t-\text{fc}_{h}|
> $ causal rolling q90 of past $|\text{deviation}_h|$ (shift-1, window 250);
`toxicity_candidate_h{h}` is the same boolean (alias kept for VPIN_Latent parity).

**Validity assessment: no, not as "toxicity" — and barely as extremeness ranking here.**
- By construction ≈10% of buckets breach (v2: 9.6–13.0% per horizon/split) —
  the rate is a design choice, not a finding.
- With corr(fc, $y$)≈0, breaches are almost exactly "buckets where $|y_t|$ is
  extreme" — a restatement of the actuals, carrying no model information.
- There are **no ground-truth labels** (no aggressor-side flags, no informed-trade
  annotations) against which toxicity could be validated. BVC $\hat D$ is itself
  an estimate; a deviation from its conditional mean is not evidence of toxicity.

**What would validate them (proposed enrichment tests, none yet run):**
1. Do breach buckets precede larger signed returns / volatility over the next
   $k$ buckets, vs matched non-breach buckets with similar $|y_t|$?
2. Do breach *clusters* (episodes) carry the effect, or only singletons?
3. Is the effect stable across splits/series, or a calibration-window artefact?
Until at least (1) passes out-of-sample, rename in all reporting to
**`large_deviation_h{h}`** and describe toxicity language as aspirational only.

---

## 6. Forecasts: diffusion or mean?

**Currently: conditional mean only.** `fc_h{h}`/`fcD_h{h}` propagate the OU
*drift* — $\mathbb E[X_{t+j}\mid\mathcal F_t]$ by iterating
$\bar X + e^{-\kappa_X\Delta}(X-\bar X)$ from the anchor's filtered state —
and the $dW$ term is dropped (its conditional expectation is zero, and it is
never simulated). Predictive variance exists **only at h=1**
(`var_D_pred`, UKF innovation covariance), used for residuals/coverage —
which is how we know it fails (coverage 0.36–0.44).

**What a full predictive forecast requires (not yet implemented):**
1. Propagate the state **covariance** over the horizon without updates:
   $P_{a+j} = \Phi_j P_a \Phi_j^\top + \sum \Phi Q \Phi^\top$ (exact OU $Q$ per step).
2. Compute predictive moments of the *nonlinear* observation by sigma points
   (the UKF machinery already exists): $\mathbb E[\tanh(X/2)]$,
   $\mathrm{Var}(\hat D_{t+h})$ including both state uncertainty and
   compound-Poisson/mark variance $\Delta m_2 e^A$ (with $E[e^A]$ under the
   predictive distribution of $A$, not $e^{\mathbb E[A]}$).
3. Report per-horizon intervals and check coverage by horizon — the exact
   diagnostic that currently fails at h=1 would then be extendable to h=5/15.

**Why this matters most here:** when $\mathrm{Var}(X)$ is huge (this run:
stationary sd ≈ 82, filtered sd ≈ 48), $\tanh(\mathbb E[X]/2)$ saturates to
±1 while the diffusion-integrated $\mathbb E[\tanh(X/2)]$ shrinks toward 0.
The plug-in mean forecast is therefore *guaranteed* to look like a coin flip
at ±1 — worse than zero — even if the underlying state distribution were
correct. The v2 notebook's experimental `rmse_integrated`/`rmse_plugin`
columns show the same ordering (integrated ≤ plugin in most splits), consistent
with this diagnosis. **No h>1 forecast from this model should be interpreted
until diffusion-integrated predictive moments replace plug-in means.**

---

## 7. Recommendations (priority order)

1. **Stop interpreting $\sigma_X$/$\kappa_X$ from current fits.** Add bounds or a
   prior keeping HL$_X$ ≥ a few buckets; report profile quasi-nll over $\sigma_X$.
2. **Adopt M2 (constant direction + OU activity) as the reported baseline**;
   require M4 to win OOS (quasi-nll *and* forecast scores vs zero baseline)
   before any directional-dynamics claim.
3. **Implement diffusion-integrated h-step predictive moments** (Section 6)
   and per-horizon coverage; retire plug-in $\tanh(\mathbb E[X]/2)$ forecasts.
4. **Bounded-$y$ likelihood prototype** for the balance channel; compare OOS
   log-score/coverage against the Gaussian-on-$\hat D$ specification.
5. **Lengthen calibration** (≥20 days) and rerun the §1 checklist; check whether
   $\sigma_X$ saturation/collapse persists — if yes, it is a specification
   finding, not a tuning issue.
6. **Rename toxicity flags** to `large_deviation_h{h}` in reports until an
   enrichment test (Section 5) passes out-of-sample.
7. **Simulation recovery at fitted settings** (n≈434, BVC-like saturation in the
   DGP) to establish what is identifiable at all before the next empirical claim.

*Implementation principle (requirement.md §20, endorsed): prefer a smaller,
identifiable, validated model over a more elaborate specification whose
parameters cannot be reliably estimated.*
