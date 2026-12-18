# 14.06 Novelty, primacy and time dynamics

**Not in the STAT 404 notes** · part of [14 Online A/B testing](../README.md) · [back to the graph](../../README.md)

**What is learned:** how to tell whether a lift is real or a 3-day novelty spike, why the daily dashboard curve
is a blend of users at different stages, and how exposure-age analysis recovers the long-run effect.

## Sources

| Method | Where it comes from |
| --- | --- |
| Novelty and primacy effects | Kohavi, Tang & Xu (2020), ch. 23; Dmitriev, Gupta et al. (2017), "A dirty dozen: twelve common metric interpretation pitfalls", KDD |
| Learning effects and long-term holdouts | Hohnhold, O'Brien & Tang (2015), "Focusing on the long-term: it's good for users and business", KDD (Google) |
| Heterogeneous effects over time | Chen, Liu & Xu (2019), "How A/B tests could go wrong: automatic diagnosis of invalid online experiments", WSDM |

## Effects that change with exposure

- **Novelty:** users try a new feature because it is new; the effect is largest on the first days and fades.
- **Primacy (change aversion):** users are used to the old experience, so a change first hurts and the effect
  improves as they adapt.
- **Learning:** users slowly change behaviour in response to the treatment (Google found users learned to
  ignore ads over months); the effect keeps drifting for longer than any test runs.

A launch needs the **steady-state** effect `τ_∞`. A short test mostly sees users in their first days of
exposure. In this folder

```
τ(a) = τ_∞ + (τ_0 − τ_∞) exp(−a / λ),     a = days since the user's first exposure
```

## Why the dashboard curve misleads

Users enter the experiment on their first active day, so on calendar day `d` the treated users are a mix of
exposure ages. The cumulative lift on the dashboard drifts down as older users accumulate, but it is a blend,
not `τ(a)`, and at 2 weeks it still overweights new exposures.

**What to do:**

1. **Plot the lift by days since first exposure** (the exposure-age or cohort curve), not by calendar day. A
   flat curve says no novelty; a decaying one shows where it levels off.
2. **Read the lift among users exposed long enough** (age ≥ 7 or 10 days), or fit the decay and extrapolate
   `τ_∞`. Caveat: users with long exposure entered early, and early entrants are often heavier users.
3. **Run full weeks** so day-of-week effects are balanced, and run long enough to see the curve flatten.
4. **Keep a long-term holdout** ([14.05](../05-metric-alignment-surrogate-index/)) when the decision is big.

## Code in this folder

| File | What it does |
| --- | --- |
| [`novelty.py`](novelty.py) | user-day simulation with staggered entry and weekly seasonality; cumulative dashboard lift; lift by exposure age; fitted decay; a primacy scenario |

```bash
python 14-online-ab-testing/06-novelty-and-time-dynamics/novelty.py    # ~1 s
```

**Novelty:** `τ_0 = 0.40`, `τ_∞ = 0.05`, `λ = 3` days; 60 000 users, each active on 60% of days.

| | after 3 days | 7 days | 14 days | 28 days |
| --- | --- | --- | --- | --- |
| cumulative dashboard lift | 0.343 | 0.244 | 0.153 | 0.099 |

A test stopped at 3 days reports **7×** the long-run effect; even at 4 weeks it is still 2× too high.

| exposure age (days) | 0 | 2 | 4 | 6 | 8 | 10 | 14 | 20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| estimated lift | 0.392 | 0.216 | 0.158 | 0.108 | 0.091 | 0.062 | 0.038 | 0.031 |
| true `τ(a)` | 0.400 | 0.230 | 0.142 | 0.097 | 0.074 | 0.062 | 0.053 | 0.050 |

The fitted decay gives `τ_∞ = 0.041` (SE 0.005; true 0.05) and `λ = 3.4` (true 3.0). The lift among user-days at
age ≥ 10 is 0.046 (SE 0.009). (The SEs from the curve fit ignore that the same users appear at several ages, so
they are somewhat too small.)

**Primacy:** `τ_0 = −0.30` recovering to `τ_∞ = +0.10`. The cumulative lift is −0.243 after 3 days, −0.140 after 7,
−0.041 after 14 and +0.032 after 28: a short test would kill a change that is good in the long run.

## Knowledge gap

**What this folder leaves out**

- Distinguishing novelty from a changing user mix (new vs returning users react differently).
- Cookie-cookie-day and post-period designs that measure user learning directly (Hohnhold et al. 2015).
- Time-varying treatment effects in switchback designs ([14.04](../04-interference/)).

**Prerequisites to shore up**

- Nonlinear least squares; repeated measures and correlated observations within users
  ([11](../../11-split-plot-and-repeated-measures/)).

**Open questions / further study**

- How long must a test run before the exposure-age curve can be trusted to have flattened?

## Connections

- ← [11 Split-plot and repeated measures](../../11-split-plot-and-repeated-measures/): user-days are repeated
  measures on users; users are the unit of analysis.
- ↔ [14.05 Surrogate index](../05-metric-alignment-surrogate-index/): a novelty spike in the surrogates breaks
  surrogacy; the long-term holdout catches it.
- → [14.03 Sequential tests](../03-peeking-and-sequential-tests/): stopping early because the lift looks big
  is most dangerous exactly when the lift is a novelty spike.
