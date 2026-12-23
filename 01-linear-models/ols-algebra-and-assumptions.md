# OLS algebra, standard errors and assumptions: a cheat sheet

**STAT 404 ch. 2.4–2.6, 2.8** · [back to 01 Linear models](README.md) · code: [`ols_algebra.py`](ols_algebra.py)

My own summary of the least-squares algebra I keep needing, with the places where my first version was wrong
marked as **correction**. Every number below comes from `python 01-linear-models/ols_algebra.py`.

## 1. Core OLS algebra

| Quantity | Formula | Notes |
| --- | --- | --- |
| Estimator | `β̂ = (XᵀX)⁻¹ Xᵀy` | there is no matrix division; in code, `solve(XᵀX, Xᵀy)` rather than forming the inverse |
| One feature, no intercept | `β̂ = xᵀy / xᵀx` | the only case where the formula is a scalar ratio. With an intercept it is the same ratio on **centred** `x` and `y` |
| Variance–covariance matrix | `Var̂(β̂) = σ̂² (XᵀX)⁻¹`, with `σ̂² = RSS / (n − p)` | `p × p`; off-diagonals are covariances between coefficients |
| Standard error of `β̂ⱼ` | `SE(β̂ⱼ) = σ̂ √[(XᵀX)⁻¹]ⱼⱼ` | the square root of **one diagonal entry**, not of the whole matrix |

### Covariance intuition

`Xᵀy` on raw data is a sum of cross-products, not a covariance. Centre every predictor and `y`, divide by
`n − 1`, and the same products become sample covariances:

```
Cov̂(Z) = Z_cᵀ Z_c / (n − 1)        Cov̂(Z, y) = Z_cᵀ y_c / (n − 1)
slopes = Cov̂(Z)⁻¹ Cov̂(Z, y)          intercept = ȳ − z̄ᵀ · slopes
```

`Z` here is the predictors **without** the column of ones: centring is what absorbs the intercept, so this
form gives the slopes only and the intercept comes back from the means. The `n − 1` cancels, which is why the
raw-products formula and the covariance formula agree. With one predictor it is the familiar
`slope = Cov(x, y) / Var(x)`. The script checks that both routes give the same `β̂` to machine precision.

## 2. My insight: the spread of `x` drives the standard error

For a slope in a model with an intercept, the diagonal entry `[(XᵀX)⁻¹]ⱼⱼ` has a closed form:

```
SE(β̂ⱼ) = σ̂ / √( (n − 1) · s²ⱼ · (1 − R²ⱼ) )        VIFⱼ = 1 / (1 − R²ⱼ)
```

where `s²ⱼ` is the sample variance of predictor `j` and `R²ⱼ` is the R² from regressing `xⱼ` on the other
predictors. So **the more the predictor varies, the smaller the SE of its coefficient**: doubling the
spread of `x` halves the SE, the same gain as quadrupling `n`. Each piece has a design reading:

- `σ̂`: noise in `y`. Blocking and covariate adjustment ([03](../03-randomized-blocks-and-two-way/),
  [12](../12-variance-reduction-ancova-cuped-cupac/)) shrink it.
- `n − 1`: more runs.
- `s²ⱼ`: **spread the design points out**. This is why two-level factorials put every factor at its extreme
  `±1` levels ([05](../05-two-level-factorials/)), and why a dose study with all doses bunched together learns
  almost nothing about the slope.
- `1 − R²ⱼ`: keep predictors uncorrelated. Orthogonal designs make `R²ⱼ = 0` (VIF = 1); collinear ones
  inflate the SE by `√VIF`.

Simulation, `n = 50`, `σ = 1`, the same design reused across 4000 samples:

| sd of `x` | theory `σ / √Sxx` | SD of the 4000 slopes | mean reported SE | SD of the SE |
| --- | --- | --- | --- | --- |
| 0.5 | 0.310 | 0.309 | 0.309 | 0.031 |
| 1.0 | 0.155 | 0.155 | 0.155 | 0.015 |
| 2.0 | 0.078 | 0.077 | 0.077 | 0.008 |

The spread of the **estimate** across samples is what the SE estimates, so those two columns track each
other; the spread of the **predictor** is what pushes both down.

## 3. Duplicating every row once

Stack the data on top of itself, `X → [X; X]`, `y → [y; y]`:

| | What happens | Why |
| --- | --- | --- |
| Gram matrix | `XᵀX → 2XᵀX`, `Xᵀy → 2Xᵀy` | block stacking: `[X; X]ᵀ[X; X] = XᵀX + XᵀX` |
| `β̂` | unchanged | `(2XᵀX)⁻¹ (2Xᵀy) = (XᵀX)⁻¹ Xᵀy` |
| `σ̃²` | `2 RSS / (2n − p)` | RSS doubles, residual DF become `2n − p` |
| SE | shrinks by the exact factor `√((n − p) / (2n − p))` | `σ̃² · ½(XᵀX)⁻¹` against `σ̂² (XᵀX)⁻¹` |
| Inference | invalid | the copies are not independent; p-values and CIs claim information that was never collected |

**Correction.** I first wrote that the SE drops by about `√2` and that small samples *damp* the drop. The
exact ratio `√((n − p)/(2n − p))` is always **below** `1/√2 ≈ 0.707`, so in small samples the SE drops by
*more* than `√2`, not less: the fake DF gain is largest when `n − p` is small. Example from the script:
`n = 30`, `p = 3` gives 0.688; `n = 10`, `p = 2` would give 0.667. It tends to 0.707 as `n` grows.

This is the same mistake as analysing sessions when users were randomized: copies (or near-copies) of a unit
inflate `n` without adding information. See [14.10](../14-online-ab-testing/10-geo-experiments-clustered-variance/)
and the cluster-robust SEs in [`robust_se.py`](robust_se.py).

## 4. SD vs SE vs the sampling distribution

| Term | What it is | Computed from |
| --- | --- | --- |
| Sampling distribution of `β̂ⱼ` | the distribution of `β̂ⱼ` over imaginary repeated samples | theory or simulation |
| SD of that distribution | the **true** spread of `β̂ⱼ` | needs the true `σ`: `σ √[(XᵀX)⁻¹]ⱼⱼ` |
| SE | an **estimate** of that SD from the one dataset | `σ̂` (classic), the sandwich / HC formula, or the bootstrap |

One dataset gives one `β̂ⱼ` and one SE. If you redraw (or bootstrap) the data many times, the SD of the many
`β̂ⱼ` values **is** the quantity the SE estimates. It is not "the SD of the SE": that is a different number,
the meta-uncertainty in the SE itself (last column of the table above, about 10% of the SE at `n = 50`).
In the script one sample has SE 0.151 and a 2000-draw bootstrap SE of 0.146.

## 5. Assumptions, how to test them, and what to do if they fail

| Assumption | How to test | If it fails |
| --- | --- | --- |
| Linearity and zero conditional mean, `E[ε | X] = 0` | residuals vs fitted, partial-residual plots; Ramsey RESET | add splines or polynomials, transform features, or fit a GAM / nonlinear model. If the cause is an omitted confounder, only design (randomization) truly fixes it |
| Homoscedasticity | scale–location plot; Breusch–Pagan / White | robust (HC / sandwich) SEs, WLS, or a variance-stabilizing transform of `y` (Box-Cox, in the [README](README.md)) |
| Independence | Durbin–Watson, ACF of residuals; check groups and time order | cluster-robust SEs, mixed effects ([10](../10-random-effects/), [11](../11-split-plot-and-repeated-measures/)), GLS / ARIMA errors, joint or survival models |
| No (severe) collinearity | VIF, condition number of `X`, rank | drop or merge features, ridge / PCA, or collect more varied data (in an experiment: an orthogonal design) |
| Normality of errors | Q–Q plot; Shapiro–Wilk | often fine at large `n` (CLT for `β̂`); otherwise bootstrap, a GLM, or a robust fit |

Notes on the table:

- **Only the first assumption affects bias.** Heteroscedasticity, dependence and non-normality leave `β̂`
  unbiased and break the **SEs**; collinearity inflates the SEs but is not a violation of anything.
- Randomization guarantees `E[ε | treatment] = 0` for the treatment coefficient. That is the whole reason an
  experiment beats an observational regression ([00](../00-introduction-and-principles/), [09](../09-randomization-blocking-replication/)).
- The script implements VIF (diagonal of the inverse correlation matrix; 11.9 at correlation 0.95) and
  Koenker's Breusch–Pagan test (LM = `n R²` of `e²` on `X`; LM = 23.4, p ≈ 1e-6 when the error SD grows
  with `x`). The tests check both against `statsmodels`.
