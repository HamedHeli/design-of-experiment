# 14.05 Metric alignment: the surrogate index for long-term effects

**Not in the STAT 404 notes** · part of [14 Online A/B testing](../README.md) · [back to the graph](../../README.md)

**What is learned:** how to estimate the effect of a treatment on an outcome that takes months to observe
(D60 retention, 9-year earnings) from an experiment that runs for two weeks, by combining a *vector* of
short-term outcomes into one predicted long-term score; the two assumptions that make this valid; and the
holdout that checks them.

## Sources

| Method | Where it comes from |
| --- | --- |
| Surrogate index | Athey, Chetty, Imbens & Kang (2019), "The Surrogate Index: Combining Short-Term Proxies to Estimate Long-Term Treatment Effects More Rapidly and Precisely", NBER WP 26463 |
| Single-surrogate criterion and its failures | Prentice (1989), "Surrogate endpoints in clinical trials", *Statistics in Medicine*; Fleming & DeMets (1996), *Annals of Internal Medicine* |
| Surrogate index in online experiments | Duan, Ba et al. (2021), "Online experimentation with surrogate metrics" (LinkedIn), arXiv 2106.01421; Netflix Technology Blog on proxy metrics |
| Holdouts and long-term effects | Kohavi, Tang & Xu, *Trustworthy Online Controlled Experiments* (2020), ch. 23; Hohnhold, O'Brien & Tang (2015), "Focusing on the long-term", KDD (Google) |

## The problem

Every design in folders 00–13 and the other parts of 14 measures the response it cares about. Often the response that matters is far
away: a feed change is judged by whether users are still active after 60 days, a job-training program by
earnings years later. Waiting for it costs months per decision, and a two-week metric such as watch time can
point the wrong way (a feed of familiar clickbait raises D7 watch time and lowers D60 retention).

The surrogate index keeps the two-week experiment and replaces the long-term outcome `Y` with its best
prediction from what the experiment *can* see.

```mermaid
flowchart LR
    W["W<br/>treatment<br/>(randomized)"] --> S["S<br/>vector of 2-week surrogates<br/>watch time · new-topic repeats<br/>follows · quick skips"]
    X["X<br/>pre-treatment covariates"] --> S
    X --> Y
    S --> Y["Y<br/>D60 retention"]
    W -. "surrogacy: no arrow here" .-> Y
```

## How it works: two steps

**Step 1. Build the index on historical data.** In past (observational) data where the long-term outcome `Y`
*was* observed, fit a model for `Y` given the surrogates `S` and covariates `X`:

```
μ(s, x) = E[Y | S = s, X = x]
```

Any regression or ML model works (here a logistic regression, since D60 retention is binary). User `i`'s
**surrogate index** is the prediction `μ̂(S_i, X_i)`: their predicted D60 retention given how their first two
weeks went.

**Step 2. Evaluate the short-term A/B test.** Run the 2-week experiment, observe `S_i` for each user, plug it into
the already-trained `μ̂`, and take the difference in means between treatment (`W = 1`) and control (`W = 0`):

```
τ̂_surrogate = mean(μ̂(S, X) | W = 1) − mean(μ̂(S, X) | W = 0)
```

with the usual Welch SE computed on the index values. The index is just a new metric, so everything in
[Basics](../../basics-variance-and-standard-errors/) and [12 CUPED](../../12-variance-reduction-ancova-cuped-cupac/)
applies to it (CUPED on the index works too).

A bonus: `μ̂` averages away the part of `Y` that `S` cannot predict, so the index is *less noisy* than `Y`
itself. In the simulation the surrogate estimate has SE 0.18 pp against 0.31 pp for the D60 difference
you would get by waiting 60 days on the same 100 000 users. (That SE treats `μ̂` as fixed; with a small
historical sample add its uncertainty, for example by bootstrapping step 1.)

**The benchmark in the paper.** Athey et al. evaluate a randomized job-training program (California GAIN)
whose effect on employment was followed for 9 years (36 quarters). An index built from just the first 6
quarters of employment outcomes recovers the 9-year effect, and the bounds they derive on its bias narrow
as more quarters of surrogates are included. The "adding surrogates" table below is the same picture in
the feed setting.

## The two assumptions (what interviewers ask next)

For `τ̂_surrogate` to be unbiased for the true long-term effect, two things must hold.

### Surrogacy: `W ⊥ Y | S, X`

In the experiment, once you know a user's surrogates and covariates, knowing their treatment tells you nothing
more about `Y`. Every causal path from `W` to `Y` must pass through the observed `S`; there is no hidden
direct effect `W → Y` that bypasses `S`.

**Why a vector beats a single metric.** A single surrogate almost always violates surrogacy, because
treatments move several things at once and one metric sees only one of them. An exploration algorithm
shows users unfamiliar content: D7 watch time dips slightly and quick skips rise, but users discover new
topics they return to and creators they follow, which is what keeps them around at D60. An index built on
watch time alone reads only the dip and gets the sign wrong. Combining several *different* signals
(engagement depth, diversity and repeat-topic visits, social ties such as follows, negative feedback such as
quick skips) closes more of the paths and makes surrogacy far more plausible.

Surrogacy has a second, subtler failure: an unobserved user trait that drives both `S` and `Y`. Conditioning
on `S` then makes `W` informative about that trait (`S` is a collider of `W` and the trait), and the index is
biased even with no direct `W → Y` effect. Rich pre-treatment covariates `X` are the defence: they absorb
stable user traits.

### Comparability

The conditional relation `E[Y | S, X]` learned on historical data must still hold for the users in the new
experiment, under the new treatment. It fails when the world drifts (seasonality, a product change, a new user
mix) or when the treatment itself creates a kind of user behaviour the historical data never contained.

A shift in the *level* of retention common to both arms cancels in the difference; what breaks the estimate is
a change in the *slopes* of `Y` on the surrogates that the treatment moves.

## Why you still need a holdout

In an exploration-algorithm test both assumptions can break in exactly the ways above. A **novelty effect**
inflates two-week engagement with the new feed without the retention that engagement normally predicts (a
`W → Y` path that bypasses `S`). New feed dynamics produce surrogate combinations not seen in historical data,
so `E[Y | S, X]` is extrapolated or has changed.

The standard production playbook:

1. Run the 2-week A/B test and **decide on the ramp with the surrogate index**.
2. Ramp the treatment to most users but keep a **5–10% long-term holdout** on control.
3. After **1–3 months**, when `Y` has arrived for both groups, compare the **realized** long-term effect
   (treatment vs holdout) with what the index **predicted** for the same users.
4. Test the gap `mean(Y − μ̂ | W = 1) − mean(Y − μ̂ | W = 0)`. If it is not distinguishable from zero the index
   is validated for this kind of change; if it is, roll back or adjust the decision, and refit or extend the
   index (more surrogates, recent data) before trusting it again for similar launches.

Each holdout adds one labelled data point about the index itself. Over many launches the realized-vs-predicted
pairs tell you how far the index can be trusted, and for which kinds of change.

## Code in this folder

| File | What it does |
| --- | --- |
| [`surrogate_index.py`](surrogate_index.py) | simulated feed users with four surrogates and D60 retention; the index (logistic regression by IRLS) fitted on historical data; the two-step estimator with SE; three scenarios (assumptions hold, novelty effect, drift); adding surrogates one at a time; coverage over 300 simulated experiments; the holdout check |

```bash
python 14-online-ab-testing/05-metric-alignment-surrogate-index/surrogate_index.py    # ~3 s
```

**The model.** Two covariates (prior activity, tenure) and an unobserved engagement trait drive four surrogates.
D60 retention is logistic in the covariates and surrogates only, so surrogacy holds by construction in scenario
A. The treatment changes the surrogates by (−0.10, +0.30, +0.20, +0.15) for (D7 watch time, new-topic repeats,
creator follows, quick-skip rate). The index is fitted on 200 000 historical control users (retention 40.3%).

**Two-week experiment, 100 000 users, 50/50** (percentage points of D60 retention):

| Scenario | true effect | surrogate index (SE) | bias | wait 60 days: D60 diff (SE) |
| --- | --- | --- | --- | --- |
| A: assumptions hold | 2.88 | 3.02 (0.18) | +0.14 | 2.82 (0.31) |
| B: novelty effect (surrogacy fails) | 2.88 | 7.03 (0.18) | **+4.15** | 2.94 (0.31) |
| C: drift in `Y \| S` (comparability fails) | 1.53 | 2.59 (0.18) | **+1.06** | 1.58 (0.31) |

- In B the new feed adds a two-week bump of +0.3 to watch time and new-topic repeats that does not carry the
  retention such engagement normally brings. The index more than doubles the true effect.
- In C new-topic repeats predict retention half as strongly as they did in the historical data. The true
  effect is smaller, and the index, still using the old slope, overstates it by 70%.

**Why a vector: scenario A, adding surrogates one at a time** (true effect +2.88 pp):

| Surrogates in the index | estimate (SE) |
| --- | --- |
| D7 watch time | −1.31 (0.15) |
| + quick-skip rate | −2.48 (0.16) |
| + creator follows | −0.24 (0.17) |
| + new-topic repeats (all four) | **+2.91** (0.18) |

Watch time alone says the change *hurts* retention, and with a small SE: precision is no protection against a
violated assumption. The bias vanishes only once every surrogate the treatment moves is in the index.

**Calibration in scenario A:** over 300 experiments of 20 000 users the mean estimate is 2.83 (true 2.88), the
sd of the estimates 0.415 against a mean SE of 0.406, and the 95% CI covers the true effect 95% of the time.

**Holdout playbook:** ramp to 95%, 5% holdout, 200 000 users, D60 read after 60 days:

| Scenario | predicted | realized (SE) | gap (SE) | p | verdict |
| --- | --- | --- | --- | --- | --- |
| A: assumptions hold | 2.68 | 2.83 (0.51) | +0.16 (0.41) | 0.70 | index confirmed |
| B: novelty effect | 6.48 | 2.76 (0.50) | −3.72 (0.41) | < 0.0001 | index failed |
| C: drift | 2.66 | 1.05 (0.50) | −1.61 (0.43) | 0.0002 | index failed |

Testing the residual gap is more powerful than comparing two separate estimates: `Y − μ̂` has less variance
than `Y` (SE 0.41 vs 0.51), because the index removes the part of each user's retention that their own
surrogates explain.

## Knowledge gap

**What this folder leaves out**

- **Bias bounds.** Athey et al. bound the bias when surrogacy fails partly, in terms of how much of the
  treatment's effect on `Y` the surrogates explain. Not implemented here.
- **Estimators beyond the plug-in.** The paper also gives surrogate-score (propensity) and doubly robust
  versions; with an ML index, cross-fitting (as for CUPAC in [12](../../12-variance-reduction-ancova-cuped-cupac/))
  keeps the inference honest.
- **Choosing surrogates and the horizon.** Which short-term metrics to include, how many weeks to wait, and how
  to trade bias against delay. LinkedIn and Netflix describe search procedures; Athey et al. show the bias
  shrinking with more quarters.
- **Long-term effects without surrogates:** holdouts kept for a year, cookie-cookie-day designs that measure
  user learning (Hohnhold et al. 2015), and combining experimental and observational data (Athey, Chetty &
  Imbens 2020, "Combining experimental and observational data to estimate treatment effects on long-term
  outcomes").

**Prerequisites to shore up**

- Conditional independence and colliders: why conditioning on a post-treatment variable can create bias
  (Hernán & Robins, *Causal Inference: What If*, ch. 8).
- Logistic regression and IRLS ([01 Linear models](../../01-linear-models/) covers the least-squares case).
- [Basics](../../basics-variance-and-standard-errors/): the Welch SE that both steps use.

**Open questions / further study**

- How should a team decide which changes are "similar enough" to past validated launches to trust the index
  without a new holdout?
- When the treatment is itself a learning system (an exploration algorithm, a bandit in
  [13](../../13-adaptive-experiments-bandits/)), its effect on `S` keeps changing as it learns: how long must the
  short-term window be?

## Connections

- ← [09 Randomization](../../09-randomization-blocking-replication/): step 2 is an ordinary randomized comparison;
  only the response is new. Step 1 is observational and relies on assumptions randomization cannot supply.
- ← [12 CUPED/CUPAC](../../12-variance-reduction-ancova-cuped-cupac/): both replace `Y` by a model prediction.
  CUPAC predicts from *pre*-treatment features to reduce variance and stays unbiased by design; the surrogate
  index predicts from *post*-treatment outcomes to save time, and its unbiasedness rests on surrogacy and
  comparability.
- ← [13 Adaptive experiments](../../13-adaptive-experiments-bandits/): an exploration algorithm is the treatment
  in the running example, and the bandit's own short-term reward is a single surrogate with all of its risks.
- ← [Basics](../../basics-variance-and-standard-errors/): the index has less variance than `Y`, so its SE is smaller.
- ↔ [14.06 Novelty and time dynamics](../06-novelty-and-time-dynamics/): a novelty spike in the surrogates is
  scenario B; exposure-age curves can spot it before the holdout does.
- → [14.07 Guardrails and ramping](../07-guardrails-and-ramping/): the index decides the ramp; guardrails and the
  long-term holdout protect it.
