# 14.02 Trustworthiness: sample ratio mismatch and A/A tests

**Not in the STAT 404 notes** · part of [14 Online A/B testing](../README.md) · [back to the graph](../../README.md)

**What is learned:** the two checks that tell you whether an online experiment's numbers can be believed at all,
before anyone looks at the lift.

## Sources

| Method | Where it comes from |
| --- | --- |
| Sample ratio mismatch | Fabijan, Gupchup et al. (2019), "Diagnosing sample ratio mismatch in online controlled experiments", KDD; Kohavi, Tang & Xu (2020), ch. 21 |
| A/A tests | Kohavi, Tang & Xu (2020), ch. 19 |
| Twyman's law ("any figure that looks interesting is probably wrong") | Kohavi, Tang & Xu (2020), ch. 3 |

## Sample ratio mismatch (SRM)

If the design sends each user to treatment with probability `q`, the arm counts are `Binomial(n, q)`. A
chi-square goodness-of-fit test (1 df) checks the observed split:

```
X² = Σ_k (n_k − n q_k)² / (n q_k)
```

With a million users, 50.16 / 49.84 is already significant at `p < 0.001`. A mismatch means something added or
removed users in one arm *after* randomization: the treatment crashes on an old app version and those users
never log an exposure, a redirect loses some, a bot filter reacts to the new page. The users lost are rarely a
random subset, so every metric comparison is biased, usually in a flattering direction (the unhappy users
vanished). The fix is to find the cause; reweighting cannot recover users you did not observe.

Practical rules: run SRM on every experiment, with a strict threshold (`p < 0.001`) because it runs often; also
run it within segments (platform, browser, day) to locate the cause.

## A/A tests

Assign users to two identical arms and run the full pipeline. Over many A/A tests the p-values must be
uniform: 5% below 0.05, and a flat histogram. A pile-up near 0 means the SE is too small (wrong unit of
analysis, a ratio metric without the delta method of [14.01](../01-power-and-ratio-metrics/), ignored
clustering); near 1, too large. A/A tests also catch SRM bugs in the assignment code itself and give the
empirical variance of every metric for power calculations.

## Code in this folder

| File | What it does |
| --- | --- |
| [`srm.py`](srm.py) | SRM chi-square test, the split that triggers it by `N`, a simulated crash that drops low-engagement treated users, A/A p-value checks with the right and the wrong unit of analysis |

```bash
python 14-online-ab-testing/02-trustworthiness-srm-and-aa/srm.py    # ~2 s
```

**Split that is significant at p < 0.001:** 51.65/48.35 at 10 000 users, 50.52/49.48 at 100 000, 50.16/49.84
at 1 M, 50.05/49.95 at 10 M.

**A crash that silently drops low-engagement treated users** (1 M users, true effect 0):

| crash rate among old-app treated users | share treated | SRM p | apparent lift (p) |
| --- | --- | --- | --- |
| 0 | 50.00% | 0.95 | −0.27% (0.13) |
| 5% | 49.80% | 9 × 10⁻⁵ | +0.34% (0.06) |
| 20% | 49.26% | 2 × 10⁻⁴⁸ | **+0.86%** (2 × 10⁻⁶) |
| 50% | 48.06% | ≈ 0 | **+4.13%** (10⁻¹⁰⁷) |

A change that does nothing looks like a significant win, and only the SRM check reveals it.

**A/A tests, 1 000 reps** (users with 10 correlated sessions each): analysed per user, 3.9% of p-values are
below 0.05 and the KS test does not reject uniformity (p = 0.15); analysed per session as if independent,
**42%** are below 0.05.

## Knowledge gap

**What this folder leaves out**

- Other invariant checks: pre-period metrics balanced across arms (a "pre-period A/A"), carry-over from
  previous experiments on the same users, and triggering (analysing only users who could see the change).
- Sequential SRM checks during the test (an always-valid version, as in [14.03](../03-peeking-and-sequential-tests/)).

**Prerequisites to shore up**

- The chi-square goodness-of-fit test; why p-values are uniform under the null.

**Open questions / further study**

- Fabijan et al. (2019) give a taxonomy of SRM root causes from Microsoft experiments; it is the best list of
  what goes wrong in practice.

## Connections

- ← [09 Randomization](../../09-randomization-blocking-replication/): SRM checks that randomization actually
  happened as designed; an A/A test is a randomization test on two identical arms.
- ← [14.01 Power](../01-power-and-ratio-metrics/): A/A tests validate the SE formulas used there.
