# 14.09 Mixed results: some metrics go up, others go down

**Not in the STAT 404 notes** · part of [14 Online A/B testing](../README.md) · [back to the graph](../../README.md)

**What is learned:** a step-by-step answer to one of the most common experimentation interview questions,
framed as **problem → root-cause analysis**, and a script that runs every step on a simulated test.

## The question

> Your experiment on search recommendations comes back with mixed results: some metrics go up and others go
> down. What do you do?

**The common miss:** jumping straight to "which metric moved more?" or "which metric matters more?".
Interviewers expect the **experimentation mechanics first**: is the result trustworthy (sample ratio mismatch),
is each movement real (statistical significance, corrected for many metrics), is it big enough to matter
(practical effect size, read from the confidence interval), and is it stable over time (novelty and primacy
effects)? Only then is the conflict a product question, and it is answered by finding the **root cause**: the
one mechanism that explains why some metrics went up and others down.

## Sources

| Idea | Where it comes from |
| --- | --- |
| Trust first, SRM, practical vs statistical significance | Kohavi, Tang & Xu (2020), ch. 2–3 and 21; Fabijan et al. (2019), "Diagnosing sample ratio mismatch in online controlled experiments", KDD |
| Interpreting conflicting metrics | Dmitriev, Gupta, Kim & Vaz (2017), "A dirty dozen", KDD; Deng & Shi (2016), KDD |
| Novelty and primacy | Kohavi, Tang & Xu (2020), ch. 23; [14.06](../06-novelty-and-time-dynamics/) |
| Multiple metrics | Holm (1979), "A simple sequentially rejective multiple test procedure", *Scand. J. Statistics* |

## The playbook

| Step | Problem it rules out | Check | If it fails |
| --- | --- | --- | --- |
| **0. Restate the goal** | arguing about metrics with no decision rule | which metric is the goal (OEC), which are drivers, guardrails, diagnostics ([14.08](../08-metrics-search-and-recommendations/)); the practical threshold set before the test | agree on it now, and say the post-hoc choice is weaker evidence |
| **1. Trust** | the split itself is broken: users missing from one arm (logging bug, crash, bot filter, redirect) | **SRM** χ² test of the user counts, overall and by day, platform, browser ([14.02](../02-trustworthiness-srm-and-aa/)); A/A history; invariant metrics | **stop**: every metric is biased in an unknown direction; find the root cause first |
| **2. Noise** | with 11 metrics at α = 0.05, about one "moves" by chance | p-values with users as the unit (delta method, [14.01](../01-power-and-ratio-metrics/)); **Holm** (or FDR) across metrics ([14.07](../07-guardrails-and-ramping/)) | a movement that does not survive correction is not part of the story |
| **3. Size** | "significant" but tiny, or "not significant" but underpowered | the **95% CI** against the practical threshold: flat, inconclusive, real-but-small, or real-and-meaningful | inconclusive goal metric → extend the test, CUPED ([12](../../12-variance-reduction-ancova-cuped-cupac/)), or a more sensitive surrogate |
| **4. Time** | a first-week spike (novelty) or dip (primacy) | lift by week or by **days since first exposure** ([14.06](../06-novelty-and-time-dynamics/)); run full weeks | judge on the steady state, not the 14-day average |
| **5. Mechanism** | the metrics conflict because the change does two things | the diagnostics in the problem → root-cause table of [14.08](../08-metrics-search-and-recommendations/); **segments** (new vs returning, query type, platform) with the same multiple-testing caution; numerator and denominator of every ratio separately (mix shifts) | if no single mechanism explains all movements, suspect a bug or an interaction with another test |
| **6. Decide** | shipping on a driver (CTR) that the goal metric contradicts | goal metrics decide, guardrails can block, drivers and diagnostics explain | ship / don't ship / iterate (keep the good part, remove the bad) / extend |

Also worth naming in an interview: **interference** between users ([14.04](../04-interference/)) and whether
the short-term goal metric predicts the long-term one ([14.05](../05-metric-alignment-surrogate-index/)).

## Code in this folder

| File | What it does |
| --- | --- |
| [`mixed_results.py`](mixed_results.py) | 14-day simulation of a search-recommendation test (reusing the user model of [14.08](../08-metrics-search-and-recommendations/metrics.py)); SRM test; Holm across 11 metrics; CI-vs-threshold classification; week 1 vs week 2 novelty/primacy check; a decision rule; a logging-bug scenario |

```bash
python 14-online-ab-testing/09-mixed-results-playbook/mixed_results.py    # ~2 s
```

**The scenario.** The new module brings a small real relevance gain (`rel` 0.60 → 0.63) and eye-catching
suggestions that steal clicks while they are new: `bait(day) = 0.01 + 0.20·exp(−day/3)`. 100 000 users per arm,
14 days, practical threshold 1% relative.

| Metric | role | 14-day lift (95% CI) | Holm | week 1 | week 2 | week 1 vs 2 | 14-day size |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CTR | driver | +7.1% (+6.9, +7.4) | yes | +10.5% | +3.7% | novelty (fading) | meaningful |
| long-click rate | driver | −0.9% (−1.3, −0.6) | yes | −4.9% | +3.2% | primacy (recovering) | too small |
| good-click share | diagnostic | −7.5% (−7.8, −7.3) | yes | −14.0% | −0.5% | primacy (recovering) | meaningful |
| short-click (pogo) share | diagnostic | +25.2% (+24.3, +26.0) | yes | +47.0% | +1.6% | primacy (recovering) | meaningful |
| dwell per click | diagnostic | −6.4% (−6.7, −6.0) | yes | −12.1% | −0.1% | fading | meaningful |
| reformulation rate | driver | +0.4% (+0.1, +0.7) | yes | +2.1% | −1.3% | primacy (recovering) | too small |
| abandonment rate | diagnostic | −8.5% (−9.0, −8.0) | yes | −12.6% | −4.4% | fading | meaningful |
| queries per task | diagnostic | +0.2% (+0.0, +0.3) | yes | +1.0% | −0.7% | primacy (recovering) | too small |
| task success rate | goal | −0.7% (−1.0, −0.4) | yes | −3.8% | +2.4% | primacy (recovering) | too small |
| conversions per user | goal | −0.9% (−2.5, +0.7) | no | −4.1% | +2.4% | primacy (recovering) | inconclusive |
| queries per user | diagnostic | −0.0% (−1.1, +1.0) | no | +1.0% | −1.0% | sign flip | inconclusive |

Week 2 goal metrics: task success **+2.4% (+2.0, +2.8)**, conversions per user **+2.4% (+0.3, +4.5)**.
Decision: **ship, and keep a holdout to confirm.**

**Reading it as problem → root cause.**

1. *Problem:* CTR up 7%, reformulation up, dwell down 6%, success and conversion slightly down over 14 days.
   This is the mixed result in the question.
2. *Trust:* SRM p = 1. The split is fine.
3. *Noise and size:* 9 of 11 metrics survive Holm; conversion over 14 days is inconclusive, success is real but
   below the 1% threshold. On the 14-day averages alone there is no decision.
4. *Time:* almost every metric changes between weeks. CTR's lift fades (novelty); success, conversion and
   reformulation start bad and recover (primacy-like). **One root cause shows up as novelty on one metric and
   as primacy on others**: a new, attention-grabbing module steals clicks while it is new.
5. *Mechanism:* pogo share +47% in week 1, back to +1.6% in week 2, confirms that the extra clicks were
   bounces. Once the novelty fades, the relevance gain shows: success and conversion are up 2.4%.
6. *Decision:* goal metrics are meaningfully better in week 2, so ship; keep a holdout because week 2 is one
   week; consider reducing the module's visual prominence, which caused the early harm.

**Had the test stopped after week 1**, every check would have said "real and meaningful": CTR +10.5%,
reformulation +2.1%, success −3.8%, conversion −4.1%. The decision would have been "don't ship" for a change
that helps.

**A logging bug.** If the module drops the logs of 30% of treated users who reformulate 3+ times, the treatment
arm has 83 680 users vs 100 000 (SRM p ≈ 0), reformulation now looks *better* (−1.4%) and conversions per user
much worse (−13.1%, because the dropped users are heavy users). The playbook stops at step 1. Without the SRM
check, the analyst would be explaining an artifact.

## A two-minute interview answer

> "Before deciding what moved more, I'd check whether anything really moved. First trust: an SRM test on the
> user split, because a logging or crash issue that drops users from one arm biases every metric. Second,
> significance with users as the unit and a correction for the number of metrics, and the confidence interval
> of each lift against the change we said in advance would matter, so I separate flat, inconclusive and
> meaningful. Third, time: I'd plot the lift by days since exposure, because a new recommendation module often
> gets novelty clicks. Then I'd look for the one mechanism that explains the pattern. CTR up with more
> reformulation and shorter dwell usually means people click and bounce: the short-click share and queries
> per task would show it. The goal metric, say task success or conversion at steady state, decides; CTR is a
> driver and only matters through it. If the goal is inconclusive I'd extend or use CUPED; if it's worse I
> wouldn't ship, but I'd try to keep the part that helped."

## Knowledge gap

**What this folder leaves out**

- **Weighted OECs**: combining several goal metrics into one number with agreed trade-off weights
  (e.g. 1% conversion = 3% sessions).
- **Heterogeneous effects**: a change that helps one segment and hurts another produces mixed averages;
  causal forests or pre-registered segments are the tools.
- **Interactions between concurrent experiments** as a root cause of inexplicable patterns.

**Prerequisites to shore up**

- Confidence intervals and the link between a CI and a test ([Basics](../../basics-variance-and-standard-errors/));
  the family-wise error rate.

**Open questions / further study**

- How should the practical threshold be set: from the cost of shipping, from historical effect sizes, or from a
  decision-theoretic loss?

## Connections

- ← [14.08 Metrics](../08-metrics-search-and-recommendations/): the metric roles and the problem → root-cause
  table this playbook uses at step 5.
- ← [14.02 SRM](../02-trustworthiness-srm-and-aa/), [14.06 Novelty](../06-novelty-and-time-dynamics/),
  [14.07 Guardrails](../07-guardrails-and-ramping/): steps 1, 4 and the Holm correction.
- → [14.05 Surrogate index](../05-metric-alignment-surrogate-index/): when the conflict is between short-term
  drivers and the long-term goal.
