# 14.08 Metrics for search and recommendations, and why they disagree

**Not in the STAT 404 notes** · part of [14 Online A/B testing](../README.md) · [back to the graph](../../README.md)

**What is learned:** which metrics a search or recommendation test reports, what role each plays (goal,
driver, guardrail, diagnostic, trust), and how to go from a **conflicting pattern** (CTR up, reformulation up,
dwell down, conversion down) to its **root cause**.

## Sources

| Idea | Where it comes from |
| --- | --- |
| Goal / driver / guardrail / diagnostic metrics, the OEC | Kohavi, Tang & Xu (2020), *Trustworthy Online Controlled Experiments*, ch. 6–7 |
| Metric interpretation pitfalls | Dmitriev, Gupta, Kim & Vaz (2017), "A dirty dozen: twelve common metric interpretation pitfalls in online controlled experiments", KDD |
| Long clicks, dwell time as satisfaction | Fox et al. (2005), "Evaluating implicit measures to improve web search", *ACM TOIS*; Kim et al. (2014), "Modeling dwell time to predict click-level satisfaction", WSDM |
| Query reformulation as dissatisfaction | Hassan, Jones & Klinkner (2010), "Beyond DCG: user behavior as a predictor of a successful search", WSDM |
| Good abandonment | Li, Huffman & Tokuda (2009), "Good abandonment in mobile and PC internet search", SIGIR |
| Interleaving for rankers | Chapelle, Joachims, Radlinski & Yue (2012), "Large-scale validation and analysis of interleaved search evaluation", *ACM TOIS* |

## Metric roles

A test reports dozens of metrics; they are not equals. Decide each one's role **before** the test, so the
decision rule is not invented after the results are seen.

| Role | Question it answers | Search / recommendation examples | Decides the launch? |
| --- | --- | --- | --- |
| **Goal** (OEC, north star) | Did users get what they came for, in a way that lasts? | task (session) success rate, conversions per user, sessions per user, retention | yes |
| **Driver** (surrogate) | A faster, more sensitive signal believed to move the goal | CTR, long-click rate, reformulation rate, time to first long click | only through the goal ([14.05](../05-metric-alignment-surrogate-index/)) |
| **Guardrail** | What must not get worse | latency, error rate, revenue, creator/seller exposure, complaints | can block ([14.07](../07-guardrails-and-ramping/)) |
| **Diagnostic** (debug) | *Why* did the goal and drivers move? | good-click share, short-click (pogo) share, dwell per click, abandonment, queries per task | no; explains |
| **Trust** (invariant) | Can the numbers be believed at all? | user split (SRM), page views per user in an unchanged part of the product | stops the analysis ([14.02](../02-trustworthiness-srm-and-aa/)) |

## The metric catalogue

### Search

| Metric | Definition (unit of analysis = user) | Up is | How it can lie |
| --- | --- | --- | --- |
| **CTR** | clicks / queries | ambiguous | rises with clickbait and with *worse* results that need more clicking; falls when the answer is on the page |
| **Long-click rate** | clicks with dwell ≥ 30 s / queries | good | threshold is arbitrary; long reading of a bad page also counts |
| **Good-click share** | long clicks / clicks | good | a **mix shift** in the denominator (fewer easy clicks) moves it without any change in quality |
| **Short-click (pogo) share** | clicks with dwell < 10 s / clicks | bad | navigational queries (a quick visit to a known site) are short and successful |
| **Dwell time per click** | total dwell / clicks | ambiguous | long dwell = engaged, *or* struggling to find the answer on the page |
| **Query reformulation rate** | queries followed by a rewritten query / queries | bad | some rewrites are exploration (refining a good result), not failure |
| **Abandonment rate** | queries with no click and no reformulation / queries | ambiguous | **good abandonment**: the answer was on the results page |
| **Queries per task** | queries / search tasks | bad | needs a task (session) segmentation that is itself a model |
| **Time to first long click** | seconds from query to the first satisfied click | bad | only defined for successful queries: survivor bias |
| **Task success rate** | tasks ending in a long click, an on-page answer or a conversion / tasks | good | the success definition is a modelling choice; validate it against surveys or ratings |
| **Conversions per user** | purchases, sign-ups, bookings / users | good | noisy (rare events), so often underpowered; lagged |
| **Queries per user, sessions per user** | volume | ambiguous / good | more queries can mean more engagement or more struggle; sessions per user is closer to "users came back" |

### Recommendations and feeds

| Metric | Up is | Typical conflict |
| --- | --- | --- |
| Impressions-to-click CTR, play/start rate | ambiguous | thumbnails and titles that oversell raise starts but lower completion |
| Completion rate, watch/listen time per start | good | short items inflate completion; long items inflate watch time |
| Total time spent per user | ambiguous | can rise through compulsive use while satisfaction and retention fall |
| Skip / hide / "not interested" / unfollow rate | bad | cheap actions; rise when users are shown more items, not only worse ones |
| Diversity, novelty, catalogue coverage | good (to a point) | trades off with short-term CTR; matters for long-term retention and for creators |
| Creator-side: uploads, creators with ≥ 1 view | guardrail | a ranker that concentrates views on popular items wins on CTR and loses supply ([14.04](../04-interference/)) |
| Return rate (D1, D7), retention (D30, D60) | good | the real goal; slow, so proxied by drivers ([14.05](../05-metric-alignment-surrogate-index/)) |
| Survey satisfaction, ratings | good | sparse, biased response; the best label for which drivers to trust |

## Problem → root-cause analysis for conflicting metrics

Each pattern below is a **symptom**. The first column is what the dashboard shows; the next ones are the
candidate root causes and the cut of the data that separates them.

| Problem (what you see) | Likely root causes | How to diagnose | Usually means |
| --- | --- | --- | --- |
| **CTR ↑, reformulation ↑** | clicks on off-target results (clickbait snippets, eye-catching suggestions); worse relevance that needs more attempts | short-click share, good-click share, queries per task; CTR by result position and by result type | users click more because they did **not** find it |
| **CTR ↑, dwell time ↓** | pogo-sticking: users click, bounce back, click again; or a mix shift toward navigational queries | dwell distribution (not the mean); short-click share; split by query type (navigational vs informational) | bad, unless the mix shifted |
| **CTR ↑, conversion / satisfaction ↓** | the change optimizes attention, not the task; or novelty on clicks only | goal metrics by week / exposure age ([14.06](../06-novelty-and-time-dynamics/)); funnel: click → add-to-cart → purchase | do not ship on CTR |
| **CTR ↓, success ↑** | **good abandonment**: answers moved onto the results page | abandonment with no reformulation; on-page interactions; survey | good |
| **Reformulation ↓, abandonment ↑** | users give up instead of rewriting (bad) or got the answer on the page (good) | return rate within the session and next day; does the same user search the same intent again later? | depends; check the return |
| **Dwell time ↑** | engagement with a better result, or struggle on a worse page | dwell with subsequent reformulation vs without; scroll depth | ambiguous by itself |
| **Queries per user ↑** | more engagement, or more failed attempts | queries per task vs tasks per user | good only if tasks per user rose |
| **Good-click share ↓ with success ↑** | **ratio mix shift**: the change removed easy, successful clicks from the denominator | look at numerator and denominator separately; per-query metrics | not a harm |
| **Everything ↑ a little, conversion flat** | real small gain; conversion underpowered | conversion's CI vs a practical threshold; CUPED ([12](../../12-variance-reduction-ancova-cuped-cupac/)) | extend or use a sensitive surrogate |
| **Metrics move only in week 1** | novelty / primacy | lift by exposure age ([14.06](../06-novelty-and-time-dynamics/)) | read the steady state |
| **Many metrics move "too well"** | sample ratio mismatch: users silently dropped from one arm | SRM test overall and by segment, day, browser ([14.02](../02-trustworthiness-srm-and-aa/)) | stop and fix |

The general rule: **a driver that disagrees with the goal metric is a question, not a verdict.** Find the
mechanism that produces *both* movements; then the goal metric decides. For the full decision procedure,
see [14.09 Mixed results](../09-mixed-results-playbook/).

## Code in this folder

| File | What it does |
| --- | --- |
| [`metrics.py`](metrics.py) | user → task → query simulation of a search engine (relevance, lures, on-page answers, clicks, dwell, reformulation, conversion); 11 metrics as ratios of per-user sums with delta-method SEs; three treatment scenarios |

```bash
python 14-online-ab-testing/08-metrics-search-and-recommendations/metrics.py    # ~2 s
```

The model: each query has a relevant top result with probability `rel`; with probability `bait` an
eye-catching off-target item wins the click (the user bounces back); with probability `inline` a relevant
answer is shown on the page. A query is *satisfied* by an on-page answer or a click with dwell ≥ 30 s; an
unsatisfied query is reformulated with probability 0.6. Every metric is a ratio of per-user sums, analysed
with the delta method because the user is the randomization unit ([14.01](../01-power-and-ratio-metrics/)).

100 000 users per arm; lifts relative to control (all p < 0.001 unless marked):

| Metric | role | A: clickbait (`bait` 0.15) | B: answers on page (`inline` 0.3) | C: better ranking (`rel` 0.66) |
| --- | --- | --- | --- | --- |
| CTR | driver | **+13.0%** | **−23.2%** | +4.7% |
| long-click rate | driver | −13.1% | −29.5% | +10.0% |
| good-click share | diagnostic | −23.2% | −8.2% | +5.0% |
| short-click (pogo) share | diagnostic | +77.8% | +27.0% | −17.0% |
| dwell per click | diagnostic | −20.5% | −7.4% | +4.4% |
| reformulation rate | driver | **+6.1%** | −10.4% | −4.7% |
| abandonment rate | diagnostic | −15.2% | +81.1% | −5.2% |
| queries per task | diagnostic | +2.9% | −4.9% | −2.2% |
| task success rate | goal | **−10.4%** | **+16.6%** | +7.4% |
| conversions per user | goal | **−9.9%** | **+15.4%** | +7.0% |
| queries per user | diagnostic | +2.0% | −4.1% | −1.8% (p = 0.001) |

- **A** is exactly the interview pattern: CTR up, with reformulation up, dwell down and conversion down. The
  diagnostics (pogo share +78%) name the root cause: the extra clicks are bounces.
- **B** is the mirror image: CTR falls 23%, yet the change is the best of the three. Judged on CTR it would be
  killed. Its good-click and pogo shares also look worse, but only through a mix shift: on-page answers removed
  the easy, successful clicks from the denominator.
- **C** is what a real improvement looks like: every metric tells the same story.

## Knowledge gap

**What this folder leaves out**

- **Interleaving** (Chapelle et al. 2012): for rankers, mixing both rankings into one result list is 10–100×
  more sensitive than an A/B test on CTR. Now covered in [14.13](../13-interleaving-rankers/).
- **Offline relevance metrics** (NDCG, MRR from human ratings) and how well they predict online metrics.
- **Learning a weighted OEC** from many drivers (e.g. by regressing long-term retention on short-term metrics,
  which is the surrogate index of [14.05](../05-metric-alignment-surrogate-index/)).
- **Metric sensitivity analysis**: which metric detects known-good changes with the fewest users.

**Prerequisites to shore up**

- The delta method for ratio metrics ([14.01](../01-power-and-ratio-metrics/)); conditional probability for
  reading the mix shifts.

**Open questions / further study**

- Deng & Shi (2016), "Data-driven metric development for online controlled experiments", KDD; Machmouchi &
  Buscher (2016), "Principles for the design of online A/B metrics", SIGIR.

## Connections

- ← [14.01 Power and ratio metrics](../01-power-and-ratio-metrics/): every metric here is a ratio of per-user sums.
- ↔ [14.05 Surrogate index](../05-metric-alignment-surrogate-index/): drivers are surrogates; when they
  disagree with the goal, surrogacy has failed for this change.
- → [14.09 Mixed results](../09-mixed-results-playbook/): the step-by-step decision when these metrics disagree.
