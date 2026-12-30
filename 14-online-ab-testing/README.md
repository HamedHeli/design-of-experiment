# 14 Online A/B testing: from a two-arm design to a trustworthy launch decision

**Not in the STAT 404 notes** · [back to the graph](../README.md)

**What is learned:** what changes when the experiment runs on millions of users of a live product, and the
methods for each of the problems that change brings.

## What is different online

Online A/B testing has massive `N` and cheap runs. A simple two-arm randomized design (a CRD with two
treatments, [02](../02-completely-randomized-designs/)), or a blocked one ([03](../03-randomized-blocks-and-two-way/)),
usually has plenty of power: with 10 million users a 0.2% relative change in retention is detectable
([14.01](01-power-and-ratio-metrics/)). The classic design questions of the course (how many runs, which
fraction, which blocks) mostly answer themselves.

The hard problems shift to **messy real-world validity**:

| Question | The problem | Folder |
| --- | --- | --- |
| Will treating user A affect user B (or creators)? | **Interference**: the A/B difference stops measuring the effect of launching to everyone | [14.04](04-interference/) |
| Are we optimizing a proxy that hurts long-term retention? | **Metric alignment**: short-term metrics vs the long-term outcome | [14.05](05-metric-alignment-surrogate-index/) |
| Is this lift real, or just a 3-day novelty spike? | **Time dynamics**: effects that change with exposure | [14.06](06-novelty-and-time-dynamics/) |
| How do we protect core business metrics while ramping? | **Shipping risk**: guardrails and staged ramps | [14.07](07-guardrails-and-ramping/) |

and underneath them sit the questions every online test must get right before any of these matter:

| Question | Folder |
| --- | --- |
| How many users, which split, and what SE for a ratio metric? | [14.01 Power and ratio metrics](01-power-and-ratio-metrics/) |
| Can these numbers be believed at all? (sample ratio mismatch, A/A tests) | [14.02 Trustworthiness](02-trustworthiness-srm-and-aa/) |
| Can I look at the results every day? | [14.03 Peeking and sequential tests](03-peeking-and-sequential-tests/) |
| Can I get the same answer with fewer users? | [12 CUPED and CUPAC](../12-variance-reduction-ancova-cuped-cupac/) |
| Should the allocation adapt while the test runs? | [13 Bandits](../13-adaptive-experiments-bandits/) |
| Randomizing whole cities or zones: what is the variance of the effect, and how many geos do I need? | [14.10 Geo experiments and clustered variance](10-geo-experiments-clustered-variance/) |
| Two treatments at the same time (billboards on top of digital ads): what does each add, and do they work better together? | [14.12 The 2×2 factorial geo design](12-factorial-geo-design/) |

and on top of them, reading the results:

| Question | Folder |
| --- | --- |
| Which metrics does a search or recommendation test report, and what role does each play? Why can CTR rise while reformulation rises and conversion falls? | [14.08 Metrics for search and recommendations](08-metrics-search-and-recommendations/) |
| Some metrics went up, others down. What do I do? (SRM, significance, CIs vs a practical threshold, novelty, root cause, decision) | [14.09 Mixed results playbook](09-mixed-results-playbook/) |
| Adoption, engagement, session length, retention, skip rate: which leads, which lags? Why can total minutes rise while most users are worse off, and how do I stop power users from deciding the test? Is my "retention" metric really conversion? | [14.11 Product metrics and power-user bias](11-product-metrics-and-power-user-bias/) |
| Comparing two rankers (search, feed, recommendations): can one page show both and let the clicks decide? Why does it need less traffic, and what can it not measure? | [14.13 Interleaving](13-interleaving-rankers/) |

```mermaid
flowchart LR
    subgraph F["Foundations"]
        P["14.01 Power · MDE<br/>delta method"]
        T["14.02 SRM · A/A tests"]
        Q["14.03 Peeking<br/>sequential tests"]
        V["12 CUPED · CUPAC"]
        GE["14.10 Geo experiments<br/>design effect · CR2"]
        FG["14.12 2×2 factorial geo design<br/>A − B · interaction · DiD"]
    end
    subgraph H["The hard problems"]
        I["14.04 Interference<br/>cluster · switchback"]
        M["14.05 Metric alignment<br/>surrogate index"]
        N["14.06 Novelty<br/>exposure-age curves"]
        G["14.07 Guardrails<br/>ramping"]
    end
    subgraph R["Reading the results"]
        MT["14.08 Metrics<br/>CTR · reformulation · dwell"]
        MX["14.09 Mixed results<br/>problem → root cause"]
        PU["14.11 Product metrics<br/>power-user bias"]
        IL["14.13 Interleaving<br/>team draft · Var(B − A)"]
    end
    P -- "A/A tests check the SE" --> T
    V -- "smaller σ², smaller N" --> P
    Q -- "every ramp check is a look" --> G
    T -- "SRM is the first guardrail" --> G
    N -- "novelty breaks surrogacy" --> M
    M -- "index decides the ramp;<br/>holdout validates it" --> G
    I -- "cluster designs cost power" --> P
    I -- "randomize geos" --> GE
    GE -- "power depends on G, not N" --> P
    GE -- "two treatments at once" --> FG
    V -- "DiD = CUPED with θ = 1" --> FG
    MT -- "metric roles · conflict patterns" --> MX
    MT -- "who the metric weights" --> PU
    PU -- "volume vs user-level conflicts" --> MX
    PU -- "casual-tier guardrail" --> G
    MT -- "clicks as credit" --> IL
    IL -- "filter first, A/B decides" --> G
    T -- "step 1: trust" --> MX
    N -- "step 4: time" --> MX
    M -- "drivers vs goal" --- MT

    click P "01-power-and-ratio-metrics/" "Power"
    click T "02-trustworthiness-srm-and-aa/" "Trustworthiness"
    click Q "03-peeking-and-sequential-tests/" "Sequential"
    click V "../12-variance-reduction-ancova-cuped-cupac/" "CUPED"
    click I "04-interference/" "Interference"
    click M "05-metric-alignment-surrogate-index/" "Surrogate index"
    click N "06-novelty-and-time-dynamics/" "Novelty"
    click G "07-guardrails-and-ramping/" "Guardrails"
    click MT "08-metrics-search-and-recommendations/" "Metrics"
    click MX "09-mixed-results-playbook/" "Mixed results"
    click GE "10-geo-experiments-clustered-variance/" "Geo experiments"
    click PU "11-product-metrics-and-power-user-bias/" "Power-user bias"
    click FG "12-factorial-geo-design/" "2x2 factorial geo design"
    click IL "13-interleaving-rankers/" "Interleaving"
```

## The three things most often forgotten: novelty, SRM, CUPED

Each is cheap to plan for at design time and expensive to discover afterwards. Put all three in the design
document of every experiment.

| | Problem if forgotten | Root cause | What to put in the design | Where |
| --- | --- | --- | --- | --- |
| **Novelty / primacy effect** | a 3-day test reports up to 7× the long-run lift (novelty), or kills a change that is good once users adapt (primacy) | users react to newness; a short test mostly sees users in their first days of exposure | run **at least 2 full weeks**; plan the **lift by days since first exposure** (not by calendar day); decide on the steady-state (week 2+) effect; keep a long-term holdout for big changes | [14.06](06-novelty-and-time-dynamics/), worked case in [14.09](09-mixed-results-playbook/) |
| **Sample ratio mismatch (SRM)** | every metric is biased, often into a convincing "win", and nothing else in the analysis reveals it | users lost or added unevenly between arms: crashes, logging gaps, bot filters, redirects, assignment bugs | state the designed split; run a **χ² SRM test at p < 0.001** on every experiment, overall and by day, platform and browser, **before reading any metric**; if it fails, stop and find the cause | [14.02](02-trustworthiness-srm-and-aa/), step 1 of [14.09](09-mixed-results-playbook/) |
| **CUPED (variance reduction)** | the test needs 2× more users or time than necessary, so it is underpowered or runs too long | the metric's variance between users is mostly pre-existing differences, not the treatment | log each user's **pre-experiment value of the metric**; analyse `Y − θ(X − X̄)`: variance falls by `1 − ρ²` (ρ = 0.7 halves it); use the reduced variance in the **sample-size calculation**; CUPAC when a model predicts `Y` better than one pre-period metric | [12](../12-variance-reduction-ancova-cuped-cupac/), power in [14.01](01-power-and-ratio-metrics/) |

## The four hard problems, in brief

### Interference ([14.04](04-interference/))

Every design in the course assumes a unit's outcome depends only on its own treatment. On a platform, users
share friends, creators share viewers, riders share drivers. What a launch needs is the **global treatment
effect** (everyone treated vs nobody), and a user-level 50/50 test can be biased either way: **competition**
for limited supply makes the A/B lift too large (in the simulated marketplace, 2× the true effect);
**network spillover** makes it too small (it misses the spillover entirely). The fix is to randomize clusters
(cities, friend communities, time slots in a switchback) so the interference stays inside one arm, paying for
it with a much larger SE. How much larger, and how to get honest SEs with few clusters, is
[14.10](10-geo-experiments-clustered-variance/).

### Metric alignment ([14.05](05-metric-alignment-surrogate-index/))

The metric a 2-week test can move (watch time) may not be the outcome the business needs (D60 retention), and
optimizing the first can hurt the second. The **surrogate index** (Athey, Chetty, Imbens & Kang 2019) learns
`E[Y | S, X]` from historical data, with `S` a *vector* of short-term surrogates, and uses its prediction as the
experiment's metric. It is unbiased under **surrogacy** (all of the treatment's effect on `Y` passes through `S`)
and **comparability** (the historical relation still holds). In the simulation a single surrogate gets the
*sign* wrong; four surrogates recover the effect. A **5–10% long-term holdout** checked after 1–3 months
validates the index.

### Time dynamics ([14.06](06-novelty-and-time-dynamics/))

Users react to newness. A **novelty** effect starts large and fades; **primacy** (change aversion) starts
negative and recovers. The cumulative lift on a dashboard blends users at different exposure ages, so a 3-day
test can report 7× the long-run effect. **Plot the lift by days since first exposure**, run full weeks, and read
the effect where the curve has flattened.

### Shipping risk ([14.07](07-guardrails-and-ramping/))

**Guardrail metrics** (crashes, latency, revenue, creator uploads) must not get worse. "Not significantly worse"
proves nothing in a small test; the right test is **non-inferiority** against a margin. With many guardrails,
control false alarms (Holm). **Ramp in stages** (1% → 5% → 25% → 50%) so that a crash-level bug is caught while
few users see it: in the simulation the ramp exposes 7× fewer user-days to a bug than going to 50% at once.

## The lifecycle of one experiment

1. **Design.** Choose the randomization unit (user, or a cluster if interference is likely), the goal metric
   (or surrogate index), guardrails with margins, the MDE and the sample size (after CUPED); plan at least two
   full weeks for novelty, the SRM check and the look schedule ([14.01](01-power-and-ratio-metrics/), [14.03](03-peeking-and-sequential-tests/), [14.04](04-interference/)).
2. **Ramp.** 1% → 5% → 25%, with a harm check on guardrails at each stage ([14.07](07-guardrails-and-ramping/)).
3. **Check trust.** SRM on every day and segment; invariant metrics balanced ([14.02](02-trustworthiness-srm-and-aa/)).
4. **Analyse** at 50%. CUPED for variance ([12](../12-variance-reduction-ancova-cuped-cupac/)), delta method for
   ratio metrics, the exposure-age curve for novelty ([14.06](06-novelty-and-time-dynamics/)), the surrogate index
   for the long-term effect ([14.05](05-metric-alignment-surrogate-index/)).
5. **Read conflicting metrics** as symptoms: check trust, noise, size and time, then find the one mechanism
   that explains them ([14.08](08-metrics-search-and-recommendations/), [14.09](09-mixed-results-playbook/)).
6. **Decide and ship**, keeping a long-term holdout for big changes; compare realized with predicted effects
   after 1–3 months, and feed the result back into the next index.

## Code in this folder

| Folder | File | Run time |
| --- | --- | --- |
| [01 Power and ratio metrics](01-power-and-ratio-metrics/) | [`power.py`](01-power-and-ratio-metrics/power.py) | ~2 s |
| [02 Trustworthiness](02-trustworthiness-srm-and-aa/) | [`srm.py`](02-trustworthiness-srm-and-aa/srm.py) | ~2 s |
| [03 Peeking and sequential tests](03-peeking-and-sequential-tests/) | [`sequential.py`](03-peeking-and-sequential-tests/sequential.py) | ~1 s |
| [04 Interference](04-interference/) | [`interference.py`](04-interference/interference.py) | ~1 s |
| [05 Metric alignment: surrogate index](05-metric-alignment-surrogate-index/) | [`surrogate_index.py`](05-metric-alignment-surrogate-index/surrogate_index.py) | ~3 s |
| [06 Novelty and time dynamics](06-novelty-and-time-dynamics/) | [`novelty.py`](06-novelty-and-time-dynamics/novelty.py) | ~1 s |
| [07 Guardrails and ramping](07-guardrails-and-ramping/) | [`guardrails.py`](07-guardrails-and-ramping/guardrails.py) | ~1 s |
| [08 Metrics for search and recommendations](08-metrics-search-and-recommendations/) | [`metrics.py`](08-metrics-search-and-recommendations/metrics.py) | ~2 s |
| [09 Mixed results playbook](09-mixed-results-playbook/) | [`mixed_results.py`](09-mixed-results-playbook/mixed_results.py) | ~2 s |
| [10 Geo experiments and clustered variance](10-geo-experiments-clustered-variance/) | [`geo_variance.py`](10-geo-experiments-clustered-variance/geo_variance.py) | ~8 s |
| [11 Product metrics and power-user bias](11-product-metrics-and-power-user-bias/) | [`power_users.py`](11-product-metrics-and-power-user-bias/power_users.py) | ~2 s |
| [12 The 2×2 factorial geo design](12-factorial-geo-design/) | [`factorial_geo.py`](12-factorial-geo-design/factorial_geo.py) | ~1 s |
| [13 Interleaving for comparing rankers](13-interleaving-rankers/) | [`interleaving.py`](13-interleaving-rankers/interleaving.py) | ~20 s |

Each sub-folder's README explains the method, shows the results of its script and has its own knowledge gap
and connections. Everything is simulated, with fixed seeds.

## Knowledge gap

**What this folder leaves out**

- **Heterogeneous treatment effects**: who benefits (causal forests, Wager & Athey 2018) and the multiple-testing
  trap of slicing by segment.
- **Triggering and dilution**: analysing only users who could see the change, then translating back to the
  whole population.
- **Experimentation platforms**: assignment hashing, overlapping experiments in layers (Tang et al. 2010,
  "Overlapping experiment infrastructure", KDD, Google), metric pipelines.
- **Quasi-experiments** when randomization is impossible: difference in differences, synthetic control,
  regression discontinuity.
- **Off-policy evaluation** of recommender changes from logged data, before any test runs.

**Prerequisites to shore up**

- [Basics](../basics-variance-and-standard-errors/), [09 Randomization](../09-randomization-blocking-replication/)
  and [11 Split-plot](../11-split-plot-and-repeated-measures/): most of this folder is those three ideas under
  new names.

**Open questions / further study**

- Kohavi, Tang & Xu, *Trustworthy Online Controlled Experiments* (2020) is the standard reference for the whole
  folder; Larsen et al. (2024), "Statistical challenges in online controlled experiments", *The American
  Statistician*, surveys the open problems.

## Connections

- ← [02 CRD](../02-completely-randomized-designs/) and [03 RBD](../03-randomized-blocks-and-two-way/): the
  two-arm test is a CRD; stratified assignment is blocking.
- ← [09 Randomization](../09-randomization-blocking-replication/): what makes every estimate here causal.
- ← [11 Split-plot](../11-split-plot-and-repeated-measures/): cluster-randomized tests and repeated user-days.
- ← [04 Factorials](../04-factorial-experiments/) and [05 2-level factorials](../05-two-level-factorials/): two treatments at once in [14.12](12-factorial-geo-design/).
- ↔ [12 CUPED/CUPAC](../12-variance-reduction-ancova-cuped-cupac/): the variance reduction every online test uses.
- ↔ [13 Bandits](../13-adaptive-experiments-bandits/): when the allocation itself should adapt.
