# 14.03 Peeking and sequential tests

**Not in the STAT 404 notes** · part of [14 Online A/B testing](../README.md) · [back to the graph](../../README.md)

**What is learned:** why checking a dashboard every day and stopping at the first `p < 0.05` breaks the 5% error
rate, and two ways to look early legitimately: group sequential boundaries and always-valid p-values.

## Sources

| Method | Where it comes from |
| --- | --- |
| Pocock boundaries | Pocock (1977), *Biometrika* |
| O'Brien-Fleming boundaries | O'Brien & Fleming (1979), *Biometrics*; Lan & DeMets (1983), alpha spending, *Biometrika* |
| Mixture SPRT, always-valid p-values | Robbins (1970); Johari, Koomen, Pekelis & Walsh (2022), "Always valid inference", *Operations Research* (Optimizely) |
| Peeking in online tests | Kohavi, Tang & Xu (2020), ch. 17; Miller (2010), "How not to run an A/B test" |

## Why peeking inflates false positives

Under the null, the z-statistic at successive looks is a random walk scaled by √n. A fixed-horizon test asks
whether it is beyond ±1.96 *at the end*; stopping at the first crossing asks whether it *ever* crossed, which is
far more likely. With 14 daily looks the false positive rate is about 22%; with 100 looks about 37%, and it goes
to 1 as the looks become continuous.

## Fix 1: group sequential boundaries

Plan `K` looks and use critical values `c_k` chosen so that the probability of crossing *any* of them under the
null is α. The joint null distribution of the z-statistics is that of Brownian motion at information fractions
`t_k`, with `Cov(Z_j, Z_k) = √(t_j / t_k)`.

- **Pocock:** the same `c` at every look. Easy early stops, but the final critical value is much larger than
  1.96, so a test that runs to the end loses power.
- **O'Brien-Fleming:** `c_k = c √(K/k)`. Almost impossible to stop on day 1, close to the fixed test at the
  end. The usual choice: you keep almost all the fixed test's power and can still stop early for a big effect
  (or a big harm, see [14.07](../07-guardrails-and-ramping/)).
- **Alpha spending** (Lan-DeMets) gives the same boundaries for looks at unplanned times.

## Fix 2: always-valid p-values (mixture SPRT)

With an estimate `d_n ~ N(θ, V_n)` and a `N(0, τ²)` mixing distribution over the effect,

```
Λ_n = √(V_n / (V_n + τ²)) · exp( τ² d_n² / (2 V_n (V_n + τ²)) )
```

is a nonnegative martingale under `θ = 0`, so by Ville's inequality `P(sup_n Λ_n ≥ 1/α) ≤ α`. The always-valid
p-value `p_n = min(1, min_{m ≤ n} 1/Λ_m)` may be checked after every user. The price is power: for a test that
in fact only looks 14 times it is conservative.

## Code in this folder

| File | What it does |
| --- | --- |
| [`sequential.py`](sequential.py) | false positive rate of peeking by number of looks; Pocock and O'Brien-Fleming constants by simulating the Brownian null; the mixture SPRT; rejection rates and stopping days for each procedure |

```bash
python 14-online-ab-testing/03-peeking-and-sequential-tests/sequential.py    # ~1 s
```

**Peeking (A/A), stop at the first p < 0.05:** 1 look 4.9%, 2 looks 8.6%, 5 looks 14%, 14 looks 22%, 30 looks
27%, 100 looks 37%.

**14 daily looks, 5 000 new users per arm per day, 20 000 simulated experiments.** Pocock: `|z| ≥ 2.62` every
day. O'Brien-Fleming: 7.87 on day 1, 2.98 on day 7, 2.10 on day 14. The effect under H1 gives the fixed test 80%
power at day 14.

| Procedure | H0: reject | H1: reject | mean stopping day (H1) |
| --- | --- | --- | --- |
| fixed horizon (one look at day 14) | 0.049 | 0.799 | 14.0 |
| peek daily at 1.96 | **0.219** | 0.876 | 6.6 |
| Pocock | 0.048 | 0.667 | 9.6 |
| O'Brien-Fleming | 0.049 | 0.783 | 10.6 |
| mSPRT, always-valid p < 0.05 | 0.009 | 0.484 | 11.6 |

O'Brien-Fleming keeps 98% of the fixed test's power and stops 3.4 days earlier on average. The mSPRT is
valid under *any* looking schedule, which is why it is conservative when you look only 14 times.

## Knowledge gap

**What this folder leaves out**

- Stopping for futility, not only for efficacy.
- Estimation after early stopping: the estimate at a stopped look is biased upward (winner's curse); conditional
  or median-unbiased estimators fix it.
- Bayesian A/B testing and its own (different) relation to optional stopping.

**Prerequisites to shore up**

- Brownian motion and its reflection principle; martingales and Ville's inequality.

**Open questions / further study**

- How to choose `τ` for the mSPRT (Johari et al. suggest the effect-size distribution from past experiments).
- Howard, Ramdas et al. (2021), "Time-uniform, nonparametric, nonasymptotic confidence sequences", *Annals of Statistics*.

## Connections

- ← [Basics](../../basics-variance-and-standard-errors/): the z-statistic `estimate / SE` whose path is simulated here.
- ↔ [13 Adaptive experiments](../../13-adaptive-experiments-bandits/): another way the data decide when to
  stop sampling an arm, with similar bias after stopping.
- → [14.07 Guardrails and ramping](../07-guardrails-and-ramping/): stage-by-stage stop rules are sequential tests.
