# 14.13 Interleaving: comparing two rankers on the same page

**Not in the STAT 404 notes as an application; the design is the paired / randomized block design of
[03](../../03-randomized-blocks-and-two-way/) with the impression as the block** · part of
[14 Online A/B testing](../README.md) · [back to the graph](../../README.md)

**What is learned:** how interleaving compares two ranking models (search, feed, recommendations) by mixing
both rankings into one page and crediting each click to the ranker that supplied the item; how team draft,
balanced and probabilistic interleaving differ; how to score an impression and handle ties; **why it needs
less traffic than an A/B test, and how much of that comes from the covariance term in the variance of the
difference** (less than the usual story says); and what interleaving cannot measure.

## Sources

| Idea | Where it comes from |
| --- | --- |
| Balanced interleaving | Joachims (2002), "Optimizing search engines using clickthrough data", KDD; Joachims (2003), "Evaluating retrieval performance using clickthrough data" |
| Team draft interleaving | Radlinski, Kurup & Joachims (2008), "How does clickthrough data reflect retrieval quality?", CIKM |
| Probabilistic interleaving | Hofmann, Whiteson & de Rijke (2011), "A probabilistic method for inferring preferences from clicks", CIKM |
| Validation against A/B tests, sensitivity | Chapelle, Joachims, Radlinski & Yue (2012), "Large-scale validation and analysis of interleaved search evaluation", *ACM TOIS* |
| Interleaving as a fast first stage before A/B | Netflix Technology Blog (2017), "Innovating faster on personalization algorithms at Netflix using interleaving" |

## The design: one page, both rankers

In an **A/B test** each user (or impression) sees the full page of *one* ranker; the two arms are different
people with different queries. In an **interleaved test** every impression shows *one* page built from *both*
rankings; the system logs which ranker supplied each item and asks whose items the user clicked.

Each impression is therefore a **within-subject comparison**: same user, same query, same moment, both
treatments. In the language of the course it is a randomized block design ([03](../../03-randomized-blocks-and-two-way/))
with the impression as the block and both treatments inside every block; the coin flips inside the page are the
randomization that keeps the comparison fair ([09](../../09-randomization-blocking-replication/)).

## The three methods

| Method | How the page is built | How a click is credited | Strength / weakness |
| --- | --- | --- | --- |
| **Team draft (TDI)** | In **each round** a coin decides which ranker picks first; each then adds its highest-ranked item not yet on the page | the item belongs to the team that picked it | simple, fair under random clicks, the industry default; can lose sensitivity when both rankers agree on most items (the shared items go to whichever team picked them, which adds noise, not signal) |
| **Balanced (BI)** | **one** coin decides who leads; the page is a merge that keeps the top-k of A and of B equally represented | the lowest clicked item fixes a depth k; count clicked items in the top k of A vs of B | the classic baseline; **biased** when clicks are random: on A = (0,1,2,3), B = (1,2,3,0) it credits B with E[o] = **+0.357** although the clicks ignore the documents (script part 2) |
| **Probabilistic (PI)** | each ranker becomes a softmax over its ranks, P(d) ∝ 1/rank(d)^τ (τ = 3); for each slot a coin picks a ranker, which **samples** an item from its softmax over the items not yet placed | **marginalise** over every team assignment that could have produced this page: the posterior P(slot from A \| page) factorises slot by slot, and the expected outcome is exact (a short convolution, checked against brute-force enumeration in the tests) | fair under random clicks and can tell rankers apart where TDI cannot; less sensitive when the softmax puts many low-ranked items on the page (here 2× the traffic of TDI), more complex logging |

Probabilistic interleaving does not need inverse-propensity weights for the live comparison; the known
sampling probabilities are what later make **off-line reuse** of the logs possible (Hofmann et al. 2013,
"Reusing historical interaction data for faster online learning to rank", WSDM).

### Worked example (team draft)

Ranker A: [1, 2, 3, 4]; ranker B: [2, 5, 1, 6].

| Round | Coin | Picks | Page so far |
| --- | --- | --- | --- |
| 1 | A first | A takes 1; B takes 2 | 1 (A), 2 (B) |
| 2 | A first | A takes 3 (2 is placed); B takes 5 (1 is placed) | 1 (A), 2 (B), 3 (A), 5 (B) |
| 2′ | *B first instead* | B takes 5; A takes 3 | 1 (A), 2 (B), 5 (B), 3 (A) |

If the user clicks docs 3 and 5, **A gets one click and B gets one: the impression is a tie**, not a win for
either ranker. The coin is flipped again **every round**, so the page is random, not a fixed function of the
two rankings; that is what makes the credit fair when users favour the top slots.

## Scoring impressions and ties

- **Impression outcome**: `o = sign(clicks credited to B − clicks credited to A)` ∈ {−1, 0, +1}. Some use the
  click difference instead of its sign; the sign is robust to users who click everything.
- **Ties** are common: 26–38% of impressions here (no click, or equal clicks). Two equivalent tests:
  a **t test** that the mean of `o` is 0 over all impressions (ties count as 0), or a **sign (binomial) test**
  on the non-tied impressions (here B wins 57.2% of 12,846 non-ties, p = 5 × 10⁻⁶⁰).
- **Aggregate before testing** when the same user or query repeats: the impressions are then clustered, so
  average `o` per query (Chapelle et al.) or per user and test those means, or use cluster-robust SEs
  ([14.10](../10-geo-experiments-clustered-variance/)).
- **What the number means**: `E[o] = 0.09` says B wins 9 points more impressions than it loses. It is a
  **preference**, not a CTR or conversion lift, and it does not convert into one. Interleaving tells you
  *which* ranker is better and how confidently; the A/B test tells you *by how much* on the business metric.

## The variance of the difference, and where the traffic saving really comes from

For two means,

```
Var(Ȳ_B − Ȳ_A) = Var(Ȳ_A) + Var(Ȳ_B) − 2 Cov(Ȳ_A, Ȳ_B)
```

**In an A/B test the covariance is exactly 0**: the arms are different users. With N impressions split in
two, each arm has N/2, so `Var = 2σ²/(N/2) = 4σ²/N`.

**In an interleaved impression both rankers are measured on the same user and query**, so a covariance
between "clicks on A's items" and "clicks on B's items" appears, and the variance of their difference is
`(σ_A² + σ_B² − 2 Cov)/N`. The covariance is the term that a paired design can exploit. But its sign is
not guaranteed, because two forces pull in opposite directions:

- **Shared context pushes it up.** A clicky user, or an easy query, produces more clicks on *both* teams.
- **Competition pushes it down.** The page has one user with limited attention: a satisfying click on A's
  item ends the search before B's item is reached.

The script measures it (part 5, TDI, clicks per team per impression), varying how different users and
queries are in their click propensity:

| Spread of clickiness between users/queries | Var A | Var B | Cov | corr | Var(B − A) | if independent |
| --- | --- | --- | --- | --- | --- | --- |
| none (SD 0) | 0.411 | 0.464 | **−0.027** | −0.06 | 0.930 | 0.875 |
| moderate (SD 0.5) | 0.458 | 0.500 | +0.036 | +0.08 | 0.886 | 0.959 |
| large (SD 1.0) | 0.493 | 0.544 | **+0.114** | +0.22 | 0.809 | 1.036 |

- With identical users, **competition wins and the covariance is negative**: the paired difference is
  *noisier* than two independent counts.
- The more users and queries differ, **the more positive the covariance**, and the more the paired design
  removes: with large heterogeneity it cuts Var(B − A) by 22%. This is the between-user and between-query
  variation that an A/B test has to carry and an interleaved test cancels inside the impression.
- Even then, **the covariance is not the main source of the saving.** Two other things matter more:
  1. **Every impression serves both arms.** An A/B test spends half its traffic on each arm and adds two
     variances; an interleaved test uses every impression for the comparison. With equal per-impression
     signal-to-noise this alone is a **factor of 4** (`4σ²/N` vs `σ²/N`), which is what part 3 shows.
  2. **Signal amplification.** A better ranker puts the good item *higher*. In an A/B test a patient user
     finds the good item anyway, so the business metric barely moves; in an interleaved page the item placed
     higher gets the click, so the preference shows up even when the outcome would not (part 4: the more
     users scroll, the smaller the A/B lift and the larger the interleaving signal).
  3. In production, A/B metrics are also **user-level with heavy-tailed users and clustered impressions**
     ([14.10](../10-geo-experiments-clustered-variance/), [14.11](../11-product-metrics-and-power-user-bias/)),
     which inflates the A/B variance by the design effect `1 + (m − 1)ρ`. The simulation leaves this out
     (independent impressions), so its 2–8× is a floor; Chapelle et al. and Netflix report one to two orders
     of magnitude.

## Results

```bash
python 14-online-ab-testing/13-interleaving-rankers/interleaving.py    # ~20 s
```

The model (one impression = a fresh query and user): 20 candidate documents with relevance ~ Beta(0.6, 2.5);
ranker X scores relevance + N(0, σ_X), so a smaller σ is a better ranker; 10 slots; a dependent click model
(the user scans down, clicks with probability `clickiness × relevance`, stops satisfied with probability
`relevance` after a click, continues to the next slot with probability 0.85). The A/B metric is the
**satisfied rate** (the impression ends in a satisfied click), the goal metric of
[14.08](../08-metrics-search-and-recommendations/).

**Impressions for 80% power** (α = 0.05), ranker A σ = 1.0, ranker B σ = 0.6, 20,000 simulated impressions:

| Test | Effect | SD per impression | Ties | Impressions needed | vs A/B |
| --- | --- | --- | --- | --- | --- |
| A/B on satisfied rate | 0.475 → 0.534 (+0.059) | 0.50 per arm | | 2,254 | 1× |
| Team draft | E[o] = +0.093 | 0.80 | 36% | 581 | **3.9× fewer** |
| Balanced | E[o] = +0.091 | 0.78 | 38% | 575 | 3.9× fewer (but biased, above) |
| Probabilistic | E[o] = +0.059 | 0.71 | 26% | 1,138 | 2.0× fewer |

**The saving grows when users are patient** (part 4, TDI):

| P(continue to next slot) | A/B lift | A/B impressions | TDI E[o] | TDI impressions | Saving |
| --- | --- | --- | --- | --- | --- |
| 0.70 | +0.065 | 1,759 | +0.078 | 733 | 2.4× |
| 0.85 | +0.049 | 3,306 | +0.089 | 634 | 5.2× |
| 0.95 | +0.042 | 4,048 | +0.106 | 493 | **8.2×** |

**Direction agrees with A/B** (part 6, 6,000 impressions each; SEs ≈ 0.009 for A/B, 0.010 for TDI):

| σ_A, σ_B | A/B lift (B − A) | TDI E[o] |
| --- | --- | --- |
| 1.0, 1.0 (equal) | +0.005 | +0.009 (both ≈ 0) |
| 1.0, 0.8 (B better) | +0.024 | +0.026 |
| 0.8, 1.0 (A better) | −0.005 (not detected) | **−0.042** (detected) |
| 0.6, 1.0 (A much better) | −0.037 | −0.101 |

Where both detect a difference they agree on the sign; on the third row the A/B test at this size misses a
difference that interleaving finds.

## Problems → root causes

| Problem | Root cause | How to diagnose | What to do |
| --- | --- | --- | --- |
| A ranker "wins" an A/A-style interleaving test (two identical or random rankers) | a biased credit rule (balanced interleaving, or a team draft with a fixed instead of per-round coin) | run an **A/A interleaving test** and a random-click simulation as in part 2; E[o] must be 0 | team draft with a coin each round, or probabilistic interleaving |
| Interleaving says B wins, the A/B test shows no lift | interleaving measures preference, not effect size: users find the good item anyway (part 4), or the gain is too small for the A/B metric | compare the A/B CI with the practical threshold; check the interleaving win rate per query class | ship only if the A/B goal metric moves enough; interleaving is a filter, not a launch gate |
| The interleaved winner loses the A/B test | list-level effects interleaving cannot see: diversity, duplicates, page layout, latency; or the blended page changes behaviour | check whether B's gain relies on items A also shows; look at latency and diversity metrics | run the full A/B test with guardrails ([14.07](../07-guardrails-and-ramping/)) before launch |
| Many ties, low sensitivity | the rankers agree on the top slots, so most clicks land on items both would show | share of pages whose top-k is identical; tie rate by query class | test the change only where the lists differ; a credit rule that ignores the shared prefix; PI |
| CI too narrow, the result does not replicate | impressions from the same user or query are treated as independent | compare impression-level and query-level SEs | aggregate per query or per user, or cluster-robust SEs ([14.10](../10-geo-experiments-clustered-variance/)) |
| Interleaving and A/B disagree for long-term or system metrics | retention, revenue per subscriber, cache hit rate and p99 latency are not properties of one blended page | none: the design cannot see them | an A/B test (with a long-term holdout, [14.05](../05-metric-alignment-surrogate-index/)) |

## Corrections to the notes this folder started from

1. **Worked example: a tie, not a win.** Doc 3 belongs to A and doc 5 to B, so clicks on both give one
   click to each team.
2. **Team draft flips a coin every round**, not once for the page; the page is random, not "deterministic
   given rankings". A single coin is what makes balanced interleaving biased.
3. **Probabilistic interleaving** samples from a softmax **over ranks** (not raw scores) and credits clicks by
   **marginalising over team assignments**; inverse-propensity weights are for reusing logged data later.
4. **The covariance is not guaranteed to be strongly positive.** Shared context makes it positive,
   competition for one user's attention makes it negative (table above), and most of the saving comes from
   using every impression for both rankers and from signal amplification, not from the covariance.
5. **No "shared" team in standard team draft**: every item on the page belongs to the team that picked it.
   Treating the common top prefix as shared (and ignoring its clicks) is a variant some teams use.

## Code in this folder

| File | What it does |
| --- | --- |
| [`interleaving.py`](interleaving.py) | team draft (with optional fixed coins for the worked example), balanced and probabilistic interleaving; credit rules; exact PI credit by convolution (and by brute force for the tests); exact expected outcome under random clicks; a dependent click model; impressions needed for A/B vs interleaving; the covariance of team clicks |

## Knowledge gap

**What this folder leaves out**

- **Optimized interleaving** (Radlinski & Craswell 2013, WSDM) and **multileaving** of more than two rankers
  (Schuth et al. 2014).
- **Credit beyond clicks**: dwell-weighted or purchase-weighted credit, and interleaving for feeds where
  "engagement" is watch time rather than a click.
- **Debiasing for presentation**: grids, carousels and modules where position effects are not a simple list.
- **Off-policy evaluation** from logged interleaving data (counterfactual estimators).

**Prerequisites to shore up**

- Paired designs and blocking ([03](../../03-randomized-blocks-and-two-way/)); the variance of a difference
  ([basics](../../basics-variance-and-standard-errors/)); power and sample size ([14.01](../01-power-and-ratio-metrics/)).

**Open questions / further study**

- Chapelle et al. (2012) for how interleaving and A/B outcomes agree at scale.
- Hofmann, Li & Radlinski (2016), "Online evaluation for information retrieval", *Foundations and Trends in IR*.

## Connections

- ← [03 Randomized blocks](../../03-randomized-blocks-and-two-way/): the impression is the block; both treatments inside it.
- ← [basics](../../basics-variance-and-standard-errors/): Var(B − A) = Var A + Var B − 2 Cov.
- ↔ [14.08 Metrics for search and recommendations](../08-metrics-search-and-recommendations/): clicks as the credit; the goal metric for the A/B confirmation.
- ↔ [14.10 Clustered variance](../10-geo-experiments-clustered-variance/) and [14.11 Power users](../11-product-metrics-and-power-user-bias/): the user-level variance an A/B test carries and interleaving cancels.
- → [14.07 Guardrails and ramping](../07-guardrails-and-ramping/): interleaving filters candidates; the A/B test with guardrails decides the launch.
