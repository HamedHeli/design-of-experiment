# Table of tests: the normal-theory method and its counterparts without normality

**Reference sheet for every folder** (STAT 551 exercise "Questions on methods without normality assumption",
filled in) · [back to the graph](../README.md)

**What it is:** for each classical method that assumes normal errors (2-sample t, Welch, paired t, one-way
ANOVA, randomized block ANOVA, regression), the method to use instead when the response is **multivariate
normal**, **binary**, or when you drop normality and use **ranks** or **another** distribution-free route
(permutation, bootstrap, robust SEs). Every cell names the method and its assumptions.

**Code:** [`table_of_tests.py`](table_of_tests.py) runs every row on one simulated, skewed dataset and prints
the results side by side (`python table-of-tests/table_of_tests.py`).

## Quick look

| Normal method | Multivariate normal | Proportion / binary | Non-parametric: rank | Non-parametric: other |
| --- | --- | --- | --- | --- |
| 2-sample t | two-sample Hotelling T² | two-proportion z = χ² on 2×2; Fisher's exact | Wilcoxon rank-sum = Mann–Whitney U | permutation (randomization) test |
| 2-sample t CI | T² simultaneous intervals; Bonferroni t; confidence ellipsoid | Wald / Agresti–Caffo / Newcombe CI for p₁ − p₂ | Hodges–Lehmann shift + CI | bootstrap CI; inverted permutation test |
| 2-sample t CI, unequal variance (Welch) | Behrens–Fisher T² (Nel–van der Merwe, Yao) | unpooled Wald, Newcombe (already unequal variance) | Brunner–Munzel; Fligner–Policello | bootstrap within each group (bootstrap-t) |
| paired t | one-sample Hotelling T² on differences | McNemar | Wilcoxon signed-rank | sign test; sign-flip permutation test |
| paired t CI | T² simultaneous intervals on differences | CI for (c − b)/n: Newcombe, Tango | Hodges–Lehmann (Walsh averages) CI | sign-test (order-statistic) CI for the median; bootstrap of pairs |
| 1-way ANOVA | one-way MANOVA (Wilks, Pillai) | χ² test of homogeneity (k × 2); logistic regression LRT | Kruskal–Wallis | permutation F test |
| k-sample CI, unequal variance (Welch ANOVA, Games–Howell) | Bonferroni James / Johansen T² | pairwise Newcombe CIs + Bonferroni / Holm | Dunn; Steel–Dwass; pairwise Brunner–Munzel | max-t bootstrap simultaneous CIs |
| randomized block ANOVA | two-way MANOVA without interaction | Cochran's Q; Cochran–Mantel–Haenszel; conditional logistic / GLMM | Friedman (Quade, aligned ranks) | within-block permutation test |
| regression | multivariate multiple regression | logistic regression (binomial GLM) | rank (R-) regression; Theil–Sen | HC (sandwich) SEs; quantile / Huber regression; bootstrap; permutation of a slope |

## The full table, with assumptions

Every method in the table assumes **independent units** (or independent pairs / blocks for the paired and
block rows). That assumption is not repeated in each cell; it is the one none of these methods can do without.
Random assignment is what makes it true in an experiment (see [09](../09-randomization-blocking-replication/)).

| Row | Univariate normal | Multivariate normal | Proportion / binary | Non-parametric: rank | Non-parametric: other |
| --- | --- | --- | --- | --- | --- |
| **2-sample t** | `t = (ȳ₁ − ȳ₂) / (s_p√(1/n₁ + 1/n₂))` on `n₁ + n₂ − 2` DF. **Assumes** `Y₁ᵢ ~ N(μ₁, σ²)`, `Y₂ⱼ ~ N(μ₂, σ²)`, **equal variances**, independent groups. Robust to non-normality for moderate n (CLT), not to unequal σ with unequal n. | **Two-sample Hotelling T²**: `T² = n₁n₂/(n₁+n₂) · d′S_p⁻¹d`, `F = (n₁+n₂−p−1)/(p(n₁+n₂−2)) · T² ~ F(p, n₁+n₂−p−1)`. **Assumes** p-variate normal in each group, **common covariance Σ**, `n₁ + n₂ − 2 ≥ p`. One test for all p responses at once, no multiplicity. | **Two-proportion z test** with pooled p̂ (equivalent to Pearson χ² on the 2×2 table). **Assumes** independent Bernoulli trials with constant pᵢ in each group; large counts (`np̂`, `n(1 − p̂) ≳ 5–10` per group). Small counts: **Fisher's exact test** (conditions on the margins, exact, conservative). | **Wilcoxon rank-sum / Mann–Whitney U**: rank the pooled data, compare rank sums. **Assumes** continuous distributions (midranks for ties). Tests `H₀: F₁ = F₂`; it is a test of **location shift** only if the two distributions have the **same shape** (`F₂(x) = F₁(x − Δ)`); otherwise it tests `P(Y₂ > Y₁) = ½`. | **Permutation (randomization) test** on `ȳ₁ − ȳ₂` (or on t): reshuffle group labels. **Assumes** exchangeability under H₀, which random assignment guarantees; H₀ is "same distribution" (no unit is affected), not just equal means. Exact for any distribution. |
| **2-sample t CI** | `(ȳ₁ − ȳ₂) ± t_{n₁+n₂−2, α/2} · s_p√(1/n₁ + 1/n₂)`. Same assumptions as the t test. | **T² simultaneous intervals** for any `a′(μ₁ − μ₂)`: `a′d ± c·√(a′S_p a (1/n₁ + 1/n₂))`, `c² = p(n₁+n₂−2)/(n₁+n₂−p−1) · F_{p, n₁+n₂−p−1}(α)`; or **Bonferroni t** intervals for the p components (narrower when you only want those p); or the **confidence ellipsoid**. Same assumptions as T². | CI for `p₁ − p₂`. **Wald**: `p̂₁ − p̂₂ ± z√(p̂₁q̂₁/n₁ + p̂₂q̂₂/n₂)` (unpooled), needs large n, poor coverage near 0 or 1. **Agresti–Caffo** (add 1 success and 1 failure per group) or **Newcombe hybrid score**: good coverage even for small n. | **Hodges–Lehmann shift**: estimate = median of all `n₁n₂` differences `Y₂ⱼ − Y₁ᵢ`; CI = order statistics of those differences at the Mann–Whitney critical value. **Assumes** the location-shift model (same shape), continuous distributions. | **Bootstrap CI** (percentile, BCa or bootstrap-t), resampling within each group. **Assumes** iid within groups and n large enough for the bootstrap distribution to mimic the sampling distribution (≳ 20–30 per group; skewed data need more). Or **invert the permutation test**: all Δ not rejected after subtracting Δ from group 2 (assumes the shift model). |
| **2-sample t CI, unequal variance** | **Welch**: `(ȳ₁ − ȳ₂) ± t_ν √(s₁²/n₁ + s₂²/n₂)`, Satterthwaite `ν`. **Assumes** normal in each group, `σ₁ ≠ σ₂` allowed. Safe default: loses almost nothing when variances are equal. | **Multivariate Behrens–Fisher**: `T² = d′(S₁/n₁ + S₂/n₂)⁻¹d` with an approximate F reference (**Nel–van der Merwe**, **Yao**, Krishnamoorthy–Yu). **Assumes** p-variate normal in each group, `Σ₁ ≠ Σ₂` allowed, each `nᵢ > p`. | For binary data the variance is `p(1 − p)`, so it **differs whenever the means differ**: the **unpooled Wald** interval above is already the unequal-variance version; **Newcombe** / Agresti–Caffo for small n. (Pooling is right only for the test, under H₀: p₁ = p₂.) | **Brunner–Munzel** test and CI for the relative effect `P(Y₁ < Y₂) + ½P(Y₁ = Y₂)`. **Assumes** only independence and n ≳ 10 per group (t approximation); no equal-shape or equal-variance assumption. **Fligner–Policello** for medians when both distributions are symmetric. | **Bootstrap resampling separately within each group**, ideally **bootstrap-t** studentized by the Welch SE. **Assumes** iid within each group, moderately large n. Note: a plain permutation test of means is **not** valid here when n₁ ≠ n₂ (labels are not exchangeable if variances differ); studentize the statistic first. |
| **paired t** | `t = d̄ / (s_d/√n)` on `n − 1` DF, `dᵢ = Y₂ᵢ − Y₁ᵢ`. **Assumes** differences iid `N(μ_d, σ_d²)`; independent pairs. Nothing assumed about the two measurements separately. | **One-sample Hotelling T² on the difference vectors** `dᵢ ∈ ℝᵖ`: `T² = n d̄′S_d⁻¹d̄`, `F = (n−p)/(p(n−1)) · T² ~ F(p, n − p)`. **Assumes** `dᵢ` iid p-variate normal, `n > p`. | **McNemar's test** on the discordant pairs, `b` (yes→no) and `c` (no→yes): `χ² = (b − c)²/(b + c)` on 1 DF, or exact `b ~ Bin(b + c, ½)`. **Assumes** independent pairs, one binary outcome measured twice (or on matched units); χ² needs `b + c ≳ 25`, otherwise exact. Concordant pairs carry no information. | **Wilcoxon signed-rank test** on `dᵢ`: rank `|dᵢ|`, sum the ranks of the positive ones. **Assumes** `dᵢ` continuous and **symmetric** about their median (tests median = 0). | **Sign test**: count of positive `dᵢ` ~ `Bin(n, ½)`. **Assumes** only independence and continuity (no symmetry); tests median = 0; least powerful. **Sign-flip permutation test** on `d̄`: **assumes** each `dᵢ` is symmetric about 0 under H₀ (true if the order of the two treatments was randomized within each pair). |
| **paired t CI** | `d̄ ± t_{n−1, α/2} · s_d/√n`. Same assumptions as the paired t. | **T² simultaneous intervals** on the differences: `a′d̄ ± √(p(n−1)/(n−p) · F_{p,n−p}(α) · a′S_d a / n)`; Bonferroni t for the p components. Same assumptions as paired T². | CI for the difference of paired proportions `p₂ − p₁ = (c − b)/n`: Wald `(c − b)/n ± z·√((b + c) − (c − b)²/n)/n` needs large n; **Newcombe** (method 10), **Tango score** or Agresti–Min for small n. **Assumes** independent pairs. | **One-sample Hodges–Lehmann**: estimate = median of the `n(n + 1)/2` **Walsh averages** `(dᵢ + dⱼ)/2, i ≤ j`; CI = their order statistics at the signed-rank critical value. **Assumes** `dᵢ` continuous and symmetric. | **Sign-test CI for the median difference**: `(d₍ₖ₎, d₍ₙ₋ₖ₊₁₎)` with k from `Bin(n, ½)`. **Assumes** only independence and continuity. Or a **bootstrap of the pairs** (resample `dᵢ`), assuming iid pairs and moderate n. |
| **1-way ANOVA** | `Yᵢⱼ = μ + τᵢ + εᵢⱼ`, `F = MS_trt/MS_res ~ F(k − 1, N − k)`. **Assumes** εᵢⱼ iid `N(0, σ²)`: normal, **equal variances** across the k groups, independent. Fairly robust to non-normality and, with equal nᵢ, to unequal σ. | **One-way MANOVA**: hypothesis and error SSCP matrices H, E; **Wilks' Λ** = `|E|/|E + H|`, **Pillai's trace**, Hotelling–Lawley, Roy. **Assumes** p-variate normal errors, **common Σ** in all k groups (Box's M test checks it, but is itself very non-robust), `N − k ≥ p`. **Pillai** is the most robust to violations. | **χ² test of homogeneity** on the k × 2 table (k-sample test of equal proportions), equivalently the **logistic-regression likelihood-ratio (deviance) test**, k − 1 DF. **Assumes** independent Bernoulli trials; expected counts ≳ 5. Small counts: **Fisher–Freeman–Halton** exact test. | **Kruskal–Wallis**: `H = 12/(N(N+1)) · ΣRᵢ²/nᵢ − 3(N + 1) ~ χ²_{k−1}`. **Assumes** independent samples, continuous responses; tests identical distributions, and is a test of **location** only if the shapes are the same. Follow up with Dunn's pairwise tests. | **Permutation F test**: shuffle treatment labels across all N units, recompute F. **Assumes** exchangeability under H₀, i.e. a completely randomized design (ch. 10 of the notes, [09](../09-randomization-blocking-replication/)). Exact for any error distribution. |
| **k-sample CI, unequal variance** | **Welch's ANOVA** for the overall test; pairwise intervals `ȳᵢ − ȳⱼ ± q·√(sᵢ²/nᵢ + sⱼ²/nⱼ)` with Welch DF and a multiplicity correction: **Games–Howell** (studentized range), **Dunnett T3**, or Bonferroni. **Assumes** normal within each group, variances may differ. | **Johansen's** multivariate Welch test overall; pairwise **James** / Nel–van der Merwe T² intervals with Bonferroni over the `k(k − 1)/2` pairs (and the p components). **Assumes** p-variate normal in each group, `Σᵢ` may differ, each `nᵢ > p`. | Pairwise **Newcombe** (or Agresti–Caffo) CIs for `pᵢ − pⱼ` with **Bonferroni / Holm** adjustment. Binary variances differ automatically, so no pooling. Or logistic regression with robust (sandwich) SEs and simultaneous contrasts. **Assumes** independent Bernoulli trials. | **Dunn's test** (pairwise comparisons of Kruskal–Wallis mean ranks, Bonferroni/Holm) or **Steel–Dwass** (Steel–Dwass–Critchlow–Fligner) all-pairs test; pairwise HL CIs with Bonferroni. These assume equal shapes for a location reading. Robust to unequal variances: **pairwise Brunner–Munzel** or rank-based multiple contrast tests (Konietschke, R `nparcomp`). | **Max-t bootstrap simultaneous CIs**: resample within each group, studentize every pairwise difference by its own (Welch) SE, use the bootstrap distribution of the **maximum** |t| as the common critical value. **Assumes** iid within groups, moderately large `nᵢ`. |
| **randomized block ANOVA** | `Yᵢⱼ = μ + τᵢ + βⱼ + εᵢⱼ`, `F = MS_trt/MS_res ~ F(k − 1, (k − 1)(b − 1))`. **Assumes** **additivity** (no block × treatment interaction; Tukey's 1-DF test checks it, [03](../03-randomized-blocks-and-two-way/)), εᵢⱼ iid `N(0, σ²)`, one observation per cell. | **Two-way MANOVA without interaction** (blocks as a factor): Wilks / Pillai with E on `(k − 1)(b − 1)` DF. **Assumes** p-variate normal errors, common Σ, additivity, `(k − 1)(b − 1) ≥ p`. | **Cochran's Q** for k treatments on a binary response in b blocks, `~ χ²_{k−1}` (k = 2 gives McNemar). **Assumes** independent blocks, enough blocks that are not all-0 or all-1. **Cochran–Mantel–Haenszel** for 2 treatments over strata (2×2×b), assuming a common odds ratio for its pooled estimate. Model-based: **conditional logistic regression** or a **logistic GLMM** with a random block effect. | **Friedman test**: rank the k treatments within each block, `Q = 12/(bk(k + 1)) · ΣRᵢ² − 3b(k + 1) ~ χ²_{k−1}`. **Assumes** independent blocks, continuous responses, no block × treatment interaction; H₀: treatments exchangeable within each block. With few treatments, **Quade** or **aligned-rank** (Hodges–Lehmann) tests use between-block information and have more power. | **Within-block permutation test**: permute treatment labels **independently within each block** (exactly how an RBD was randomized), recompute the RBD F. **Assumes** randomization within blocks / exchangeability within blocks under H₀; additivity for a clean interpretation. |
| **regression** | `y = Xβ + ε`, `ε ~ N(0, σ²I)`; t tests on β̂ⱼ, F tests for groups of terms. **Assumes** linearity (correct mean model), independence, **constant variance**, normal errors (the last matters least for large n). See [01](../01-linear-models/). | **Multivariate multiple regression** `Y (n × q) = XB + E`: `B̂ = (X′X)⁻¹X′Y` (OLS column by column), tests of `CB = 0` with Wilks / Pillai on the hypothesis SSCP. **Assumes** rows of E iid `N_q(0, Σ)`, common Σ, linearity, `n − rank(X) ≥ q`. | **Logistic regression** (binomial GLM, logit link); Wald z and likelihood-ratio tests. **Assumes** independent Bernoulli outcomes, **logit linear in X**, no (quasi-)complete separation, roughly ≥ 10 events per parameter. Variants: probit; log-binomial or Poisson with robust SEs for risk ratios; quasi-binomial for over-dispersed counts. | **Rank-based (R-) regression**: minimize Jaeckel's dispersion with Wilcoxon scores (R `Rfit`); tests from the drop in dispersion. **Theil–Sen** slope (median of pairwise slopes) for one predictor; Spearman / Kendall for association only. **Assumes** a linear model with iid errors from any continuous distribution; independence. Robust to outliers in y, not to high-leverage x. | **HC (sandwich) SEs** with OLS: drop normality **and** constant variance, need large n ([01 `robust_se.py`](../01-linear-models/robust_se.py)). **Quantile / median (LAD) regression** and **Huber M-estimation**: robust to heavy tails. **Bootstrap**: pairs bootstrap, wild bootstrap under heteroskedasticity. **Permutation test of a slope** (Freedman–Lane). Drop linearity too: splines, loess, GAMs. |

## How to read the columns

- **Multivariate normal** answers "I measured p responses on each unit". Running p separate t tests inflates
  the false-positive rate and ignores correlation between responses; T² / MANOVA test them jointly. The price
  is the common-covariance assumption and needing `n` comfortably larger than `p`.
- **Proportion / binary**: the variance is fixed by the mean, `p(1 − p)`, so "equal variances" cannot hold
  under the alternative, and the normal approximation needs large counts. This is the column for conversion
  rates in A/B tests ([14](../14-online-ab-testing/)).
- **Rank** methods trade a little efficiency (about 95% of the t test's when the data really are normal, often
  far more powerful with heavy tails) for robustness to outliers. Their catch: they test whether one
  distribution tends to be larger (`P(Y₂ > Y₁)`), which equals a test of means or medians only under a
  same-shape (shift) model.
- **Other** methods keep the statistic you care about (a mean difference, a slope) and get its reference
  distribution without normality: from the **randomization** itself (permutation tests, exact for an
  experiment), from **resampling** (bootstrap, approximate, needs moderate n), or from **robust variance
  estimates** (sandwich SEs, asymptotic).

## Results from the code

`python table-of-tests/table_of_tests.py` simulates lognormal (right-skewed) data with a real effect and runs
each row. Selected output (seed 1):

| Row | Univariate normal | Rank | Other |
| --- | --- | --- | --- |
| 2-sample t, n = 25 per group | t p = 0.084 | Mann–Whitney p = 0.140 | permutation p = 0.071 |
| 2-sample CI | [−0.17, 2.62] | HL shift 0.37, [−0.14, 0.96] | bootstrap [0.04, 2.68] |
| paired t, n = 25 | p = 0.0015 | signed-rank p = 0.0008 | sign test p = 0.0041; sign-flip p = 0.0012 |
| 1-way ANOVA, k = 3 | F p = 0.099 | Kruskal–Wallis p = 0.038 | (χ² on dichotomized data p = 0.030) |
| regression, t₂ errors | OLS slope 0.36 | Theil–Sen 0.31, [0.21, 0.43] | |

Two things to notice: the t and permutation p-values for means are close even with skewed data (the CLT at
work), while the HL interval is much narrower than the t interval because it estimates a **shift on the median
scale**, which is a different and, with skewed data, more stable quantity. With skewed data a rank test can
find an effect the F test misses (the ANOVA row).

## Knowledge gap

- **What the table leaves out.** Generalized estimating equations (GEE) and mixed models for clustered or
  repeated binary and count data; exact conditional methods for sparse tables; equivalence and
  non-inferiority versions of every row (TOST); count outcomes (Poisson / negative binomial) as a sixth column.
- **Prerequisites.** Exchangeability and why randomization justifies permutation tests (ch. 10 of the notes,
  [09](../09-randomization-blocking-replication/)); the delta method for ratio metrics; asymptotic relative
  efficiency (Pitman) to compare a rank test with the t test.
- **Readings.** Hollander, Wolfe & Chicken, *Nonparametric Statistical Methods* (rank rows); Johnson & Wichern,
  *Applied Multivariate Statistical Analysis*, ch. 5–7 (multivariate column); Agresti, *Categorical Data
  Analysis*, ch. 2–3, 11 (binary column); Efron & Tibshirani, *An Introduction to the Bootstrap*; Brunner,
  Bathke & Konietschke, *Rank and Pseudo-Rank Procedures* (unequal-variance rank methods).

## Connections

- [Basics](../basics-variance-and-standard-errors/): pooled vs Welch SEs, the variance of a difference, SEs for
  proportions, which every "univariate normal" cell uses.
- [02](../02-completely-randomized-designs/) and [03](../03-randomized-blocks-and-two-way/): the one-way and
  randomized block ANOVA rows.
- [09](../09-randomization-blocking-replication/): randomization tests, the "other" column's foundation.
- [01](../01-linear-models/): the regression row, its assumptions and robust SEs.
- [14](../14-online-ab-testing/): the binary column (conversion rates) and the bootstrap for ratio metrics.
