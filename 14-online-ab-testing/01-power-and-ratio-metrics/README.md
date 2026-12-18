# 14.01 Power, minimum detectable effect and ratio metrics

**Not in the STAT 404 notes** · part of [14 Online A/B testing](../README.md) · [back to the graph](../../README.md)

**What is learned:** how many users an online test needs, why massive `N` makes power the *easy* part, what an
unequal split costs, and how to get the SE right when the metric is a ratio over page views but the
randomization unit is the user.

## Sources

| Method | Where it comes from |
| --- | --- |
| Sample size for a two-sample z-test | any design text; Montgomery, *Design and Analysis of Experiments*, ch. 3.7 |
| Power and MDE in online tests | Kohavi, Tang & Xu, *Trustworthy Online Controlled Experiments* (2020), ch. 17 |
| Delta method for ratio metrics | Deng, Knoblich & Lu (2018), "Applying the delta method in metric analytics", KDD |

## Sample size and MDE

For `N` users split `q : 1 − q` and a metric with per-user sd `σ`,

```
Var(Δ̂) = σ² / (q(1 − q) N)
MDE    = (z_{1−α/2} + z_{power}) · σ / √(q(1 − q) N)          (2.80 σ / √(q(1−q)N) at α = 0.05, 80% power)
N      = (z_{1−α/2} + z_{power})² σ² / (q(1 − q) MDE²)
```

- **Massive `N`, tiny MDE.** With 10 million users a 40% retention rate can be moved by 0.09 pp (0.2% relative)
  and still be detected. That is why the hard problems online are validity, not power.
- **The split matters.** `q(1 − q)` is largest at 50/50. A 5% treatment (common during a ramp) needs 5.3× the
  users of a 50/50 test, a 1% treatment 25×.
- **Variance reduction is free sample size.** CUPED with `ρ² = 0.3` ([12](../../12-variance-reduction-ancova-cuped-cupac/))
  cuts `N` by 30%.
- **Small effects are the norm.** Most launches move key metrics by well under 1%; plan the MDE from the
  smallest effect worth shipping, not the effect you hope for.

## Ratio metrics and the delta method

Click-through rate = total clicks / total views. Users are randomized, but views are the analysis unit, and a
user's views are correlated (some users click a lot). Treating every view as independent (the binomial SE
`√(p(1 − p)/views)`) understates the SE. The delta method on per-user totals `(C_i, V_i)` gives the right one:

```
R̂ = C̄ / V̄,     Var(R̂) ≈ [Var(C) − 2R Cov(C, V) + R² Var(V)] / (n V̄²)
```

It is the cluster-robust SE of [01 Linear models](../../01-linear-models/) with users as clusters, in closed
form, and it plugs into the same z-test. The same applies to any metric whose denominator is not the
randomization unit: revenue per session, latency per request, watch time per video.

## Code in this folder

| File | What it does |
| --- | --- |
| [`power.py`](power.py) | MDE by `N`, sample size by split and with CUPED, power curve, CTR with delta-method vs naive SE, A/A false positive rates |

```bash
python 14-online-ab-testing/01-power-and-ratio-metrics/power.py    # ~2 s
```

**D60 retention 40%, α = 0.05, 80% power, 50/50:**

| N | 10 000 | 100 000 | 1 000 000 | 10 000 000 | 100 000 000 |
| --- | --- | --- | --- | --- | --- |
| MDE (pp) | 2.75 | 0.87 | 0.27 | 0.087 | 0.027 |
| MDE (relative) | 6.9% | 2.2% | 0.69% | 0.22% | 0.07% |

**Users needed to detect +0.2 pp:** 1.88 M at 50/50, 2.94 M at 20/80, 9.91 M at 5/95, 47.6 M at 1/99, and
1.32 M at 50/50 with CUPED (`ρ² = 0.3`).

**CTR (10%) over 20 000 users and 400 000 views:** delta-method SE 0.00080, naive per-view SE 0.00047, so the
naive SE is 1.7× too small. In 2 000 A/A tests the naive SE rejects a true null **24%** of the time; the
delta method 4.8%.

## Knowledge gap

**What this folder leaves out**

- Heavy-tailed metrics (revenue): capping/winsorizing, and when the CLT needs more users than you think.
- Power for relative lifts (the delta method on `Ȳ_T / Ȳ_C − 1`, in [Basics](../../basics-variance-and-standard-errors/)).
- Bootstrap SEs for metrics with no closed form (quantiles such as p95 latency).

**Prerequisites to shore up**

- [Basics](../../basics-variance-and-standard-errors/): variance of a difference, SE ∝ 1/√n.
- The delta method (first-order Taylor expansion of a function of means).

**Open questions / further study**

- How should the MDE be set: from the cost of running longer, or from the smallest effect that pays for the
  change? Kohavi et al. ch. 17; Azevedo et al. (2020), "A/B testing with fat tails", *J. Political Economy*.

## Connections

- ← [Basics](../../basics-variance-and-standard-errors/): every formula here is `estimate / SE`.
- ← [12 CUPED/CUPAC](../../12-variance-reduction-ancova-cuped-cupac/): variance reduction lowers `σ²` and with it `N`.
- → [14.02 Trustworthiness](../02-trustworthiness-srm-and-aa/): A/A tests are how a wrong SE like the naive one is caught.
