# 14.07 Guardrails and ramping: shipping without breaking the business

**Not in the STAT 404 notes** · part of [14 Online A/B testing](../README.md) · [back to the graph](../../README.md)

**What is learned:** how to protect core business metrics while a change rolls out: the right test for "not
worse" (non-inferiority), how many guardrails you can watch before false alarms take over, and why exposure is
ramped in stages.

## Sources

| Method | Where it comes from |
| --- | --- |
| Guardrail metrics, overall evaluation criterion | Kohavi, Tang & Xu (2020), ch. 7 and 21 |
| Non-inferiority tests | Wellek, *Testing Statistical Hypotheses of Equivalence and Noninferiority* (2010); FDA guidance (2016) |
| Holm's procedure | Holm (1979), *Scandinavian Journal of Statistics* |
| Safe velocity and ramping | Xu, Duan & Huang (2018), "SQR: balancing speed, quality and risk in online experiments", KDD (LinkedIn) |

## Goal metrics and guardrails

An experiment is judged on a small set of **goal metrics** (the OEC, the overall evaluation criterion). Many
more **guardrail metrics** must not get worse: crash rate, page load time, revenue, unsubscribes, creator
uploads, customer-support contacts. Guardrails come in two kinds: *trust* guardrails (SRM, see
[14.02](../02-trustworthiness-srm-and-aa/)) that say whether the experiment is valid, and *organizational*
guardrails that protect the business.

## "Not significantly worse" is not "not worse"

The usual mistake: test `H0: Δ = 0` on the guardrail and ship if it is not significant. A small or noisy test
almost always passes, whatever the true harm. The right question is non-inferiority with a margin `m`, the
largest harm you are willing to accept:

```
H0: Δ ≤ −m   vs   H1: Δ > −m
pass if  Δ̂ − z_{1−α} · SE > −m      (the one-sided lower confidence bound clears −m)
```

Now the burden of proof is on the change: a noisy test *fails* the guardrail instead of passing it.

## Many guardrails

With 10 independent guardrails and no harm on any, at least one is "significantly worse" at α = 0.05 in 40% of
experiments. Either control the family-wise error rate (Holm: sort p-values, compare the `j`-th smallest with
`α/(K − j + 1)`, stop at the first failure) or use per-metric thresholds that reflect what each metric costs.

## Ramping

Exposure is raised in stages, for example 1% → 5% → 25% → 50% → 100%:

- **Early stages** (1–5%) catch big harms such as bugs and crashes while few users are exposed. Power is low,
  but big harms do not need power.
- **The 50% stage** gives the most power for the goal metric (see [14.01](../01-power-and-ratio-metrics/)).
- **After the decision**, a small long-term holdout validates the long-run effect
  ([14.05](../05-metric-alignment-surrogate-index/)).

At each stage a one-sided test of harm can stop the ramp. These are sequential looks, so the stop rules use a
small α per look, or the boundaries of [14.03](../03-peeking-and-sequential-tests/).

## Code in this folder

| File | What it does |
| --- | --- |
| [`guardrails.py`](guardrails.py) | non-inferiority vs "not significantly worse"; ten guardrails with and without Holm; staged ramp vs 50% from day 1 |

```bash
python 14-online-ab-testing/07-guardrails-and-ramping/guardrails.py    # ~1 s
```

**A true harm of −1.5% with an accepted margin of 1%** (metric mean 1, sd 1):

| users per arm | passes "not significantly worse" | passes non-inferiority |
| --- | --- | --- |
| 2 000 | **0.92** | 0.036 |
| 20 000 | 0.68 | 0.016 |
| 200 000 | 0.00 | 0.001 |

**Ten guardrails, no harm:** at least one flags in 39.8% of experiments uncorrected, 4.7% with Holm.

**Staged ramp vs 50% from day 1.** Guardrail metric with per-user sd 1, 1 M users a day, stop if a one-sided
harm test has `p < 0.01`. Both plans check on days 1, 3, 6 and 13. The ramp is 1% (1 day), 5% (2), 25% (3),
50% (7).

| true effect | plan | P(stop at check 1, 2, 3, 4) | completes | treated user-days |
| --- | --- | --- | --- | --- |
| −0.02 (bug) | ramp | 0.36, 0.64, 0, 0 | 0.000 | **0.07 M** |
| −0.02 (bug) | 50% now | 1.00, 0, 0, 0 | 0.000 | 0.50 M |
| −0.005 | ramp | 0.03, 0.21, 0.70, 0.06 | 0.000 | **0.88 M** |
| −0.005 | 50% now | 0.57, 0.38, 0.05, 0 | 0.000 | 1.00 M |
| −0.002 | ramp | 0.02, 0.04, 0.20, 0.47 | 0.272 | 3.41 M |
| −0.002 | 50% now | 0.09, 0.17, 0.20, 0.33 | 0.203 | 4.40 M |
| 0 | ramp | 0.01 each | 0.961 | 4.24 M |
| +0.002 | ramp | 0.01, 0, 0, 0 | 0.993 | 4.33 M |

The ramp exposes **7× fewer** user-days to a crash-level bug, while a harmless or good change completes the
ramp almost as often (96–99%). Small harms (−0.2%) are hard for both plans: they need the power of the final
stage, and a quarter of them slip through. That is what the non-inferiority margin and the long-term holdout
are for.

## Knowledge gap

**What this folder leaves out**

- Choosing margins: from the business cost of each guardrail's harm.
- Automated alerting during a ramp with always-valid tests (the mSPRT of [14.03](../03-peeking-and-sequential-tests/)).
- Decision rules that combine goal and guardrail metrics (OEC construction, trade-off weights).

**Prerequisites to shore up**

- One-sided tests and confidence bounds; family-wise error rate vs false discovery rate.

**Open questions / further study**

- How fast can a team ramp safely? Xu et al. (2018) frame it as a speed-quality-risk trade-off.

## Connections

- ← [14.03 Sequential tests](../03-peeking-and-sequential-tests/): every stage check is a look.
- ← [14.02 Trustworthiness](../02-trustworthiness-srm-and-aa/): SRM is the first guardrail.
- ← [14.05 Surrogate index](../05-metric-alignment-surrogate-index/): the index decides the ramp, and the
  long-term holdout closes the loop.
