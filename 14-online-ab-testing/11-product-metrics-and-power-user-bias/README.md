# 14.11 Product metrics, and how power users hijack them

**Not in the STAT 404 notes** · part of [14 Online A/B testing](../README.md) · [back to the graph](../../README.md)

**What is learned:** the core product metrics of a feature launch (adoption, engagement, session length,
retention, skip rate and latency) and the role each plays; why a volume metric such as total listening minutes
is quietly a vote **weighted by usage**, so a few intensive users can decide an experiment; and how to design
metrics (user-level aggregation, stratified guardrails, log-scaling and capping) that do not ignore casual users.
Also: why retention needs two time windows (a cohort $T_0$ and a later $T_1$) while conversion uses one,
and why counting `confirmed` instead of `completed` bookings inflates the metric.

## Sources

| Idea | Where it comes from |
| --- | --- |
| Leading vs lagging metrics, goal / driver / guardrail roles | Kohavi, Tang & Xu (2020), *Trustworthy Online Controlled Experiments*, ch. 6–7 |
| Metric pitfalls, including heavy-user dominance and mix shifts | Dmitriev, Gupta, Kim & Vaz (2017), "A dirty dozen: twelve common metric interpretation pitfalls in online controlled experiments", KDD |
| Capping (winsorizing) to cut variance | Kohavi, Deng, Frasca, Walker, Xu & Pohlmann (2013), "Online controlled experiments at large scale", KDD |
| Heavy users enter an experiment first | Wang, Gupta, Lu, Mahmoudzadeh & Liu (2019), "On heavy-user bias in A/B testing", CIKM |
| Popularity and activity bias in collaborative filtering | Abdollahpouri, Burke & Mobasher (2017), "Controlling popularity bias in learning-to-rank recommendation", RecSys |
| DAU/MAU stickiness, adoption funnels | common product-analytics practice (no single source) |

## 1. Product metrics and their roles

| Metric | Role | How it is defined | Can you move it directly? | Why it matters / watch-outs |
| --- | --- | --- | --- | --- |
| **Feature adoption rate** | Leading (breadth) | $\dfrac{\text{unique users who tried it}}{\text{total eligible / active users}}$ | Yes (within days) | Measures reach and discovery. Define the **denominator** carefully: users who were exposed to or could reach the feature (eligible, active), not all registered users. A low value usually points to a UI visibility or onboarding problem, not to the feature itself. |
| **Engagement rate** | Leading (depth) | Intensity: $\dfrac{\text{meaningful actions (saves, likes)}}{\text{feature sessions}}$ <br> Stickiness: $\dfrac{\text{feature DAU}}{\text{feature MAU}}$ | Yes (within days / weeks) | Whether users find the feature useful enough to interact with meaningfully or come back to it. **High adoption with low engagement** means users tried it out of curiosity and bounced (and is often novelty, [14.06](../06-novelty-and-time-dynamics/)). |
| **Session length** | Diagnostic | Total time in the app or feature per visit | Indirectly; **do not target it** | The classic trap metric. Longer is not always better: it can mean delight **or** friction (a user struggling to find a song). Watch it to explain other changes, never as a goal to maximize. |
| **Retention** | Lagging (north star / outcome) | % of users who return and use the app or feature N days later (D7, D30) | No (moved through the leading metrics) | The real measure of long-term value. No single lever moves it; you move adoption and engagement and retention follows weeks later. Too slow for most tests, so it is predicted by a surrogate ([14.05](../05-metric-alignment-surrogate-index/)). |
| **Skip rate (< 30 s) and latency** | Diagnostic / guardrail | % of tracks skipped within 30 s; app or page load time | Yes (via the model / infrastructure) | Explain **why** retention or engagement might drop: irrelevant recommendations, or slow loading that makes users bounce. Latency is a standard guardrail ([14.07](../07-guardrails-and-ramping/)). |

How they connect: you change the product, the **leading** metrics move within days, and the **lagging** outcome
follows (or does not). The **diagnostics** explain the movement; the **guardrails** stop a launch that wins on
the goal by breaking something else.

```mermaid
flowchart LR
    C["Product change<br/>(new recommender)"] --> A["Adoption<br/>breadth"]
    C --> E["Engagement<br/>depth · DAU/MAU"]
    A --> E
    E --> R["Retention D7 · D30<br/>lagging outcome"]
    S["Skip rate · latency<br/>diagnostic / guardrail"] -. "explains drops in" .-> E
    L["Session length<br/>diagnostic only"] -. "explains, never a target" .-> E
```

Definitions that need a decision before the test:

- **Denominators.** "Eligible" for adoption should be users the treatment could reach, which is the triggered
  population of the experiment. Diluting with users who never saw the entry point shrinks the effect and the
  power at the same time.
- **Retention windows.** Classic Dn (active on day n exactly) and rolling Dn (active on day n or later) give
  different numbers; pick one, and only count users whose window has closed by the analysis date.
- **"Meaningful action".** Choose actions that signal value (save, add to playlist, follow), not ones that the
  change makes cheaper (a bigger like button raises likes without raising value).

## 2. Designing a metric that does not ignore casual users

When evaluating a recommendation algorithm (for example collaborative filtering on a sparse user–item matrix),
volume metrics such as total streams or total listening minutes are **dominated by power users**. A user who
listens 3 hours every day produces 180 × 7 = 1 260 minutes a week, the same weight as **126** casual users who
listen 10 minutes a week. (The often-quoted "eighteen casual listeners" compares 180 minutes a *day* with 10
minutes a *day*; on a weekly basis the gap is seven times larger.)

Three ways to balance a metric across user segments:

1. **User-level (equal-weighted) aggregation.** Compute the metric per user first, then average across users
   (the mean of means). Every user gets one vote, regardless of how much they listen. Example: **% of users with
   at least one "successful session" this week** (played a recommended track for more than 30 s without
   skipping).
2. **Stratification and guardrails.** Segment users by activity tier: casual (about 1×/week), core
   (3–5×/week), power (daily). Report the effect in each tier, and require any algorithm update to be
   **non-negative on the casual tier** before shipping (a non-inferiority test, [14.07](../07-guardrails-and-ramping/)).
3. **Log-scaling or capping.** Use $\log(1 + \text{minutes})$, or cap the daily credit (for example at 30
   minutes a day), so that moving a casual user from 0 → 10 minutes counts for far more than moving a power user
   from 180 → 200 minutes: $\log 11 - \log 1 = 2.4$ against $\log 201 - \log 181 = 0.10$, and under a 30-minute
   cap the power user's extra 20 minutes count for nothing.

The weight each choice gives to each tier (control arm of the simulation below, 100 000 users):

| Tier | share of users | of minutes | of sessions | of log(1 + minutes) | of capped minutes |
| --- | --- | --- | --- | --- | --- |
| casual (~1×/week, 10 min) | 60.2% | **3.8%** | 24.6% | 33.7% | 12.5% |
| core (~4×/week, 30 min) | 29.8% | 22.2% | 48.4% | 44.2% | 52.3% |
| power (daily, 180 min) | 10.0% | **74.1%** | 27.0% | 22.1% | 35.2% |

The casual majority holds **60% of the users and under 4% of the minutes**. A minutes metric effectively asks
the power users. Note that a **session-level ratio** (successes / sessions pooled over everyone) is not neutral
either: it is weighted by sessions, so it under-weights casual users too, only less. Only a per-user metric
gives each user one vote.

## 3. When intensive users hijack a metric: problem → root cause

A metric is **hijacked** when its movement is decided by a small, intensive group whose response differs from
the population the decision is about. The patterns below are the ways it happens, with how to spot each one.

| Problem (what you see) | Root cause | How to diagnose | What to do |
| --- | --- | --- | --- |
| **Total minutes ↑, but most users are worse off** | the metric is a usage-weighted vote; the change helps heavy users and hurts casual ones | lift by activity tier; compare the volume metric with a per-user metric (% of users with a successful session) | decide on a user-level metric; stratified casual-tier guardrail |
| **Minutes ↑ a lot, nothing else moves** | a change that inflates volume without value (autoplay, longer tracks, loops, bots streaming 24 h) **Goodhart's law** | capped or log minutes, per-user success, skips; minutes per *active hour*; bot filters | never target session length or raw minutes; cap daily credit |
| **Huge confidence intervals on minutes / revenue** | heavy tails: a few users carry most of the variance (top 10% hold 74% of minutes here) | compare SE of raw vs capped vs log metrics; look at the top 0.1% of users | **cap (winsorize) at a fixed, pre-registered value**; CUPED ([12](../../12-variance-reduction-ancova-cuped-cupac/)); here the log metric's SE is 0.3% vs 1.1% for raw minutes |
| **"Minutes per active user" ↑ while active users ↓** | **survivorship / mix shift**: casual users stopped coming, the denominator lost its low values, the average rose with nobody better off | the numerator and denominator separately; the count of active users; per-tier means | analyse per **assigned** user (zeros included), never per active user |
| **The effect shrinks as the test runs** | **heavy-user bias at entry**: heavy users visit first, so the first days' sample is mostly heavy users; casual users accumulate later | lift by days since first exposure and by the user's pre-period activity ([14.06](../06-novelty-and-time-dynamics/)) | run full weeks; weight or stratify by pre-period activity; read the steady state |
| **Per-tier results look odd or biased** | tiers defined on **in-experiment** activity, which the treatment itself changes (a user can switch tier because of the treatment) | does the tier mix differ between arms? (an SRM test within tiers, [14.02](../02-trustworthiness-srm-and-aa/)) | define tiers on **pre-experiment** activity only, like a blocking factor ([03](../../03-randomized-blocks-and-two-way/)) |
| **Offline model metric ↑, casual users get worse recommendations** | the training data are hijacked: in a sparse user–item matrix, power users fill most of the non-zero entries, so the loss (and global recall/NDCG) is fit mostly to their taste; popularity bias grows | offline metrics **averaged per user** and per tier, not pooled over interactions; coverage of long-tail items | weight users (not interactions) in the loss, or cap interactions per user; evaluate per user and per tier |
| **Revenue / ads metric disagrees with the user metric** | not every metric should be one-user-one-vote: revenue *is* volume-weighted by nature | ask which question the metric answers | report both, and state in advance which one decides; the user-level metric is usually the guardrail |

Watch-outs for the fixes themselves:

- **Pick the cap or the transform before the test.** Choosing the cap after seeing the results is a forking
  path. A product rule (30 minutes a day) or a pre-period percentile (the 99.9th) both work.
- **A log effect is not a mean effect.** A lift in mean $\log(1 + x)$ is roughly a lift in the geometric mean;
  it says "the typical user listens more", not "total listening rose", and it depends on the units of `x` and on
  how many zeros there are.
- **Equal weighting raises the noise of rare users.** A user with one session has a per-user rate of 0 or 1.
  Use metrics defined for everyone (users with ≥ 1 success, zeros included) or shrink small-sample rates.
- **Tier guardrails cost power.** The casual tier is large in users but each user carries little signal, so size
  the test for the tier-level comparison, and count the tier tests in the multiple-testing plan
  ([14.07](../07-guardrails-and-ramping/), [14.09](../09-mixed-results-playbook/)).

## 4. Retention is not conversion: anchor the user in time

A common slip when defining "retention" for a booking (or any transactional) product:

> "Users with at least one event in quarter Q who have a confirmed booking in the same Q."

That is **conversion**, not retention. It measures in-quarter search-to-book conversion (activation): did a
user who showed up also transact in the same window? It says nothing about whether users **come back** over
time.

| | Conversion (activation) | Retention |
| --- | --- | --- |
| Question | Did users who arrived in a period act in that period? | Did users who acted before come back later? |
| Time anchor | **One** window: event and outcome both in Q | **Two** windows: a cohort period $T_0$ and a later period $T_1$ |
| Denominator | Users with ≥ 1 event (search, visit) in Q | Users who completed the qualifying action in $T_0$ |
| Numerator | Of those, users with a booking in Q | Of those, users who completed **another** booking in $T_1$ |
| Speed | Fast (moves within the test) | Slow, lagging ([14.05](../05-metric-alignment-surrogate-index/)) |
| Role | Leading / driver | Lagging outcome (north star) |

A correct retention definition anchors each user in an earlier period and asks whether they return later:

$$\text{Retention}(T_0 \to T_1) = \frac{\#\{\text{guests who completed a booking in } T_0 \text{ and another in } T_1\}}{\#\{\text{guests who completed a booking in } T_0\}}$$

For example: of guests who completed a booking in cohort $T_0$ (say Q3 last year, or the window 180 days
before), what % completed another booking in $T_1$?

### Problem → root cause: "confirmed" vs "completed"

| Problem (what you see) | Root cause | How to diagnose | What to do |
| --- | --- | --- | --- |
| **Q3 bookings / retention jump right after a flexible-cancellation launch (e.g. on August 1)** | the metric counts `confirmed` bookings; free cancellation lets guests book more freely and **cancel closer to check-in**, so confirmations rise without more stays | compare `confirmed` vs `completed` counts by week; cancellation rate by days-to-check-in; split before and after the launch date | count only `completed` stays (check-out happened) |
| **The most recent cohort looks better (or worse) than older ones** | **right-censoring**: bookings whose `checkin_date` is still in the future have not had the chance to cancel or complete | the share of a cohort's bookings with `checkin_date` after the analysis date | only count bookings whose check-in (or the cancellation deadline) is before the analysis date; or wait until the window closes, as for Dn retention in section 1 |
| **"Retention" moves within a two-week test** | it is really in-period conversion (one window), not return behaviour | does the definition have a $T_0$ cohort and a later $T_1$? | rename it conversion; measure retention on a cohort with a closed $T_1$ window, or use a surrogate ([14.05](../05-metric-alignment-surrogate-index/)) |

## Code in this folder

| File | What it does |
| --- | --- |
| [`power_users.py`](power_users.py) | a week of listening for users in three activity tiers (casual, core, power); six metrics with different implied weights (volume, session-level ratio with delta-method SE, per-user rate, users with ≥ 1 success, log minutes, capped minutes); lift by tier and a casual-tier non-inferiority guardrail; three treatment scenarios |

```bash
python 14-online-ab-testing/11-product-metrics-and-power-user-bias/power_users.py    # ~2 s
```

The model: tier ~ (casual 60%, core 30%, power 10%); each day a user is active with probability 1/7, 4/7 or
0.95; an active day lasts LogNormal(median 10, 30 or 180 min, σ = 0.6); each active day is a *successful
session* with probability 0.55, 0.60 or 0.60.

100 000 users per arm; relative lifts (p < 0.001 unless marked):

| Metric | weighted by | A: tuned for heavy listeners | B: autoplay keeps playing | C: better for everyone |
| --- | --- | --- | --- | --- |
| minutes per user | volume | **+5.1%** | **+18.8%** | +3.1% (p = 0.002) |
| successful-session share | sessions | −1.6% | +0.5% (p = 0.04) | +5.2% |
| per-user success rate | one user, one vote | **−7.1%** | +0.4% (p = 0.19) | +6.0% |
| users with ≥ 1 success | one user, one vote | **−10.1%** | +0.6% (p = 0.09) | +4.5% |
| log(1 + minutes) | dampened | −4.5% | +1.2% | +1.9% |
| capped minutes (30/day) | dampened | −2.2% | +1.0% (p = 0.06) | +2.4% |
| per-user success, casual / core / power | by tier | −18.5% / +0.6% / +5.5% | +0.2% / +0.5% / +0.3% | +7.5% / +5.1% / +3.5% |
| casual-tier guardrail (lower bound > −1%) | | **fail** (−19.4%) | pass | pass |

- **A** is the hijacked metric: total minutes rise 5% and would ship, while 10% fewer users had a single
  successful session. The power tier got better recommendations, the casual tier much worse ones. Every
  user-weighted metric and the casual guardrail catch it.
- **B** is Goodhart's law: autoplay adds 25% more minutes for power users and no value for anybody. Raw minutes
  jump 19%; the dampened and per-user metrics barely move.
- **C** is a real improvement: every metric agrees. Raw minutes is the least sensitive of them (SE 1.0% against
  0.2–0.5% for the others), because its variance comes from a few heavy users.

## Knowledge gap

**What this folder leaves out**

- **Heterogeneous treatment effects** beyond fixed tiers: causal forests to find who is helped and hurt.
- **Weighted OECs**: combining several user-level metrics into one decision criterion, and learning the weights
  from long-term retention ([14.05](../05-metric-alignment-surrogate-index/)).
- **Quantile treatment effects**: the effect on the median or 10th percentile user, another way to see the
  casual tail.
- **Retention modelling**: survival curves and hazard ratios instead of fixed Dn snapshots.

**Prerequisites to shore up**

- The delta method for ratio metrics ([14.01](../01-power-and-ratio-metrics/)); blocking on a pre-treatment
  variable ([03](../../03-randomized-blocks-and-two-way/)); non-inferiority tests ([14.07](../07-guardrails-and-ramping/)).

**Open questions / further study**

- Deng & Shi (2016), "Data-driven metric development for online controlled experiments", KDD.
- Wang et al. (2019), "On heavy-user bias in A/B testing", CIKM, for the correction of short-test estimates.

## Connections

- ← [14.01 Power and ratio metrics](../01-power-and-ratio-metrics/): the session-level share is a ratio of per-user sums.
- ← [03 Randomized blocks](../../03-randomized-blocks-and-two-way/): activity tiers are a blocking factor, fixed before treatment.
- ↔ [14.05 Surrogate index](../05-metric-alignment-surrogate-index/): leading metrics as surrogates for retention.
- ↔ [14.06 Novelty](../06-novelty-and-time-dynamics/): adoption without engagement; heavy users arrive first.
- ↔ [14.07 Guardrails](../07-guardrails-and-ramping/): the casual-tier non-inferiority guardrail.
- ↔ [14.08 Search and recommendation metrics](../08-metrics-search-and-recommendations/): the metric catalogue and conflict table this part extends.
- → [14.09 Mixed results](../09-mixed-results-playbook/): what to do when volume and user metrics disagree.
