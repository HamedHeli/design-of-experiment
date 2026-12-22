# 14.10 Geo experiments: the variance of the treatment effect when whole geos are randomized

**Not in the STAT 404 notes** · part of [14 Online A/B testing](../README.md) · [back to the graph](../../README.md)

**What is learned:** why an experiment that randomizes cities, delivery zones or DMAs is limited by the number
of geos `G` and not by the number of orders `N`; the design effect and its floor; the sandwich (cluster-robust)
variance and what it keeps that the IID and White formulas throw away; why non-independence does not always
increase variance; and what to do when `G` is small.

## Sources

| Method | Where it comes from |
| --- | --- |
| Design effect `1 + (m − 1)ρ` | Kish (1965), *Survey Sampling*; Donner & Klar (2000), *Design and Analysis of Cluster Randomization Trials* |
| Cluster-robust sandwich, CR1 | Liang & Zeger (1986), *Biometrika*; Arellano (1987) |
| CR2 small-sample correction | Bell & McCaffrey (2002), *Survey Methodology*; Pustejovsky & Tipton (2018), *JBES* |
| Wild cluster bootstrap | Cameron, Gelbach & Miller (2008), *Review of Economics and Statistics* |
| When to cluster | Abadie, Athey, Imbens & Wooldridge (2023), *Quarterly Journal of Economics* |
| Geo experiments in practice | Vaver & Koehler (2011), "Measuring ad effectiveness using geo experiments" (Google); Kerman, Wang & Vaver (2017), "Estimating ad effectiveness using geo experiments in a time-based regression framework" (Google) |

## Core model and notation

Toy regression for order `i` in geo `g`:

```
Y_gi = α + β T_g + u_gi          T_g ∈ {0, 1} is assigned to the whole geo
```

| Symbol | Meaning |
| --- | --- |
| `α` | baseline expected outcome in control (`T_g = 0`). In real geo experiments this often becomes geo fixed effects `α_g` or pre-period covariates (CUPED / ANCOVA, [12](../../12-variance-reduction-ancova-cuped-cupac/)). |
| `β` | the treatment effect: the contrast between treatment and control. |
| `u_gi` | unobserved error, estimated by the residual `û_gi`. It blends **geo-wide shocks** (weather, traffic, shopper supply) with **order-level noise**. The geo-wide part is what makes two orders in the same geo correlated. |

**Model check.** Pooled OLS with cluster-robust SEs is **not** a mixed-effects model. It does not shrink geo
means through random intercepts ([10 Random effects](../../10-random-effects/)); it fits ordinary least squares
and then corrects the covariance matrix after the fit. With equal geo sizes and a geo-level treatment the two
give the same `β̂`; with unequal sizes the mixed model weights each geo by `m_g / (1 + (m_g − 1)ρ)` instead of
`m_g`, so big geos count for less.

## Regular (IID) vs geo-clustered variance

For the mean of `m` orders in one geo, with error variance `σ²` and pairwise within-geo correlation `ρ`:

```
IID:        Var(ȳ_g) = σ² / m                          assumes zero within-geo covariance
clustered:  Var(ȳ_g) = σ² / m · [1 + (m − 1)ρ]         1 + (m − 1)ρ is the design effect (DE)
                     = ρσ² + (1 − ρ)σ² / m             → ρσ² as m → ∞
```

The second line is the one to remember: the geo shock `ρσ²` is in every order of the geo, so averaging more
orders cannot remove it.

**Sandwich estimator.**

```
Var̂(β̂) = (X'X)⁻¹ [ Σ_g X_g' û_g û_g' X_g ] (X'X)⁻¹
```

The middle term keeps every **cross-product `û_gi û_gj` inside a geo**. HC0 / White keeps only the diagonal
`û_gi²`, so for a treatment that is constant within a geo it is as wrong as the IID formula (see the table in
the results below). CR1 multiplies by `G/(G − 1) · (N − 1)/(N − k)`; CR2 rescales each geo's residuals by
`(I − H_gg)^(−1/2)` and is far less biased with few geos. Both are already implemented for the order-level data
in [`robust_se.py`](../../01-linear-models/robust_se.py); here every regressor is geo-level, so the script
computes them exactly from geo sums.

| Feature | Regular / IID | Geo-clustered |
| --- | --- | --- |
| Within-geo covariance | ignored (set to 0) | kept, estimated from the residual cross-products in each geo |
| Variance of a geo mean as `m` grows | falls steadily like `1/m` | flattens toward the floor `ρσ²` |
| Effective sample size | `G × m` | `G × m / [1 + (m − 1)ρ]`, which tends to **`G/ρ`** as `m` grows |
| Main failure mode | severe undercoverage and false positives under shared shocks | still biased downward when `G` is very small (CR1 most of all) |

**A correction to a common shorthand.** The effective sample size is often summarized as "close to `G` when
`ρ > 0`". It tends to `G/ρ`, and equals `G` only when `ρ = 1`. With `ρ = 0.02` each geo is worth at most 50
independent orders, however many it has. The practical point stands: past `m ≈ 1/ρ`, more orders per geo barely
help, and only more geos do.

## Does non-independence always increase variance?

No. The sign of `ρ` decides:

| `ρ` | Variance of a geo mean vs IID | Typical cause |
| --- | --- | --- |
| `ρ > 0` | **higher** | shared shocks reinforce each other; the usual case in marketplaces |
| `ρ = 0` | the same | the IID case |
| `ρ < 0` | **lower** | errors partly cancel: a fixed per-geo capacity or budget, zero-sum allocations (one order's fast delivery slot is another's slow one) |

`ρ` cannot be very negative: `DE ≥ 0` forces `ρ ≥ −1/(m − 1)`. When regressors vary **inside** clusters (a
user-randomized test analysed per session, [12](../../12-variance-reduction-ancova-cuped-cupac/)), the
inflation is `1 + (m − 1)ρ_x ρ_u`: it depends on the correlation of the regressor as well as of the residual, and
for a regressor that is balanced inside every cluster (`ρ_x < 0`) clustering can even shrink the SE.

## Problem → root cause

| Symptom | Likely root cause | How to diagnose |
| --- | --- | --- |
| a geo test with 2 million orders reports p = 10⁻⁸ for a small lift | SE computed as if orders were independent | recompute with SEs clustered by geo; compare `N` with `G` and estimate `ρ` from an A/A period |
| clustered SEs, but A/A tests on 10 geos "find" effects 9% of the time | CR1 with a normal reference is anti-conservative for small `G` | use CR2 with `t_{G−1}`, the wild cluster bootstrap, or randomization inference |
| more orders per geo, no gain in precision | `m ≫ 1/ρ`: the geo-shock floor `ρσ²` dominates | plot `Var(ȳ_g)` against `m`; add geos, or remove the geo variance with pre-period covariates |
| clustered SE *smaller* than the IID SE | `ρ < 0`: a per-geo capacity or budget forces orders to compete | check for constraints on the geo total; this is real, not a bug |
| huge SE even with honest clustering | geos differ a lot at baseline, and only `G/2` of them are in each arm | match geos into pairs on the pre-period metric before assignment; adjust for the pre-period (ANCOVA / CUPED) |

## Code in this folder

| File | What it does |
| --- | --- |
| [`geo_variance.py`](geo_variance.py) | design effect vs simulation; false positive rates of six inference methods for G = 10, 20, 50; a negative-`ρ` (zero-sum) geo; matched pairs and ANCOVA with CR2 |

```bash
python 14-online-ab-testing/10-geo-experiments-clustered-variance/geo_variance.py    # ~8 s
```

**1. Variance of one geo's mean**, `σ² = 1`, `ρ = 0.02`, 2000 simulated geos per row:

| `m` orders | IID `1/m` | clustered `DE/m` | simulated | DE | worth this many independent orders |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.000 | 1.000 | 0.962 | 1.0 | 1.0 |
| 10 | 0.100 | 0.118 | 0.116 | 1.2 | 8.5 |
| 50 | 0.020 | 0.040 | 0.040 | 2.0 | 25.3 |
| 200 | 0.005 | 0.025 | 0.025 | 5.0 | 40.2 |
| 1000 | 0.001 | 0.021 | 0.021 | 21.0 | 47.7 |

The IID formula is 21× too small at 1000 orders, and the "worth" column saturates at `1/ρ = 50`.

**2. False positive rate at α = 0.05 with no true effect**, about 200 orders per geo, `ρ = 0.02`, 1000 A/A tests
per row (Monte Carlo error about ±0.014):

| `G` geos | IID | HC1 (White) | CR1, normal | CR2, `t_{G−1}` | wild cluster bootstrap | randomization inference |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.414 | 0.414 | 0.092 | 0.051 | 0.053 | 0.045 |
| 20 | 0.420 | 0.420 | 0.071 | 0.053 | 0.052 | 0.051 |
| 50 | 0.401 | 0.401 | 0.076 | 0.067 | 0.063 | 0.066 |

Ignoring the geo shock makes 4 in 10 A/A tests "significant", and White's HC1 does not help at all: the
problem is the off-diagonal covariance, not unequal variances. CR1 with a normal reference is too liberal with
10 geos; CR2 with `t_{G−1}`, the wild bootstrap and randomization inference hold the level.

**3. Negative correlation.** Each geo has a fixed capacity, `u_gi = ε_gi − 0.8 ε̄_g`, with `m = 10`: `ρ = −0.106`
(the lowest possible is `−1/9 = −0.111`), DE = 0.044. Over 2000 tests with 20 geos, the true SD of `β̂` is
0.029; the IID SE averages 0.135 (4.6× too big) and CR2 averages 0.028.

**4. The precision toolkit.** 20 geos, ~200 orders each, geos differ at baseline (SD 0.5), true `β = 0.05`,
1000 tests per row, CR2 SEs (`t` with `G − 1` DF, or `G/2 − 1` with pair fixed effects):

| Design / analysis | mean `β̂` | SD | mean SE | 95% CI coverage | variance vs random |
| --- | --- | --- | --- | --- | --- |
| random assignment, unadjusted | 0.047 | 0.238 | 0.232 | 0.956 | 1.00 |
| random + ANCOVA on the pre-period | 0.051 | 0.101 | 0.097 | 0.938 | 0.18 |
| matched pairs (pair fixed effects) | 0.056 | 0.107 | 0.107 | 0.954 | 0.20 |
| matched pairs + ANCOVA | 0.054 | 0.103 | 0.099 | 0.948 | 0.19 |

Either matching at assignment or ANCOVA at analysis cuts the variance about 5×, the same as having 5× as many
geos. They overlap here because both use the same pre-period metric; matching still protects against an
unlucky split and costs nothing.

## Interview takeaway

Geo experiments are limited by the **number of clusters `G`**, not the raw order count `N`. Combine:

1. **Blocking or matching at assignment**: pair geos on the pre-period metric (and size, region).
2. **CUPED / ANCOVA at analysis**, with the pre-period geo metric, for precision.
3. **Geo-clustered SEs**, and with few geos a small-`G` method: **CR2** with `t_{G−1}`, the **wild cluster
   bootstrap**, or **randomization inference**.

## Knowledge gap

**What this folder leaves out**

- Time-based geo designs: the time-based regression of Kerman et al. (2017), synthetic control and
  difference-in-differences when only a few geos can be treated.
- Spillover across geo borders (people who shop in a neighbouring city), the interference of
  [14.04](../04-interference/) at the geo level.
- Power analysis for a geo test: choose `G`, the pre-period length and the pairing from historical data.

**Prerequisites to shore up**

- [Basics](../../basics-variance-and-standard-errors/) (design effect, worked cluster-robust example) and
  [10 Random effects](../../10-random-effects/) (the intraclass correlation `ρ` as a variance component).

**Open questions / further study**

- How few geos is too few? With fewer than about 10 treated geos, even the wild bootstrap can misbehave
  (MacKinnon & Webb 2017, *Journal of Applied Econometrics*).

## Connections

- ← [01 Linear models](../../01-linear-models/): HC and CR sandwich estimators on order-level data.
- ← [11 Split-plot](../../11-split-plot-and-repeated-measures/): the geo is the whole plot; the orders are sub-plots.
- ← [12 ANCOVA, CUPED](../../12-variance-reduction-ancova-cuped-cupac/): the pre-period adjustment, and
  `cluster_randomized.py` for cities with user-level outcomes.
- ↔ [14.04 Interference](../04-interference/): why a test is randomized by geo in the first place.
- → [14.01 Power](../01-power-and-ratio-metrics/): plan the sample size with `G` and the design effect, not `N`.
