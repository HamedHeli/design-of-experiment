# 14.04 Interference: when treating one user affects another

**Not in the STAT 404 notes** · part of [14 Online A/B testing](../README.md) · [back to the graph](../../README.md)

**What is learned:** why the A/B difference stops measuring the effect of a launch when users (or creators,
drivers, advertisers) interact, which way the bias goes, and how cluster, switchback and two-sided designs fix it.

## Sources

| Method | Where it comes from |
| --- | --- |
| SUTVA, interference | Cox (1958), *Planning of Experiments*; Rubin (1980); Hudgens & Halloran (2008), *JASA* |
| Graph cluster randomization | Ugander, Karrer, Backstrom & Kleinberg (2013), KDD (Facebook) |
| Marketplace bias | Blake & Coey (2014), "Why marketplace experimentation is harder than it seems", EC (eBay); Johari, Li, Liskovich & Weintraub (2022), *Management Science* |
| Switchback designs | Bojinov, Simchi-Levi & Zhao (2023), *Management Science*; DoorDash and Lyft engineering blogs |
| Two-sided (users × creators) randomization | Bajari, Burdick, Imbens et al. (2023), "Experimental design in marketplaces", *Statistical Science* |

## The estimand changes

Every design in folders 00–13 assumes **no interference**: unit `i`'s outcome depends only on unit `i`'s
treatment (part of SUTVA). A launch decision needs the **global treatment effect**

```
GTE = E[Y | everyone treated] − E[Y | nobody treated]
```

With interference, a 50/50 user-level test compares treated and control users *in a half-treated world*, and
that difference can be biased in either direction.

**Negative spillover: competition for a shared resource.** In a marketplace with fixed supply (rooms, drivers,
ad budgets) a treatment that makes users book more takes bookings away from control users. Control looks
worse than "nobody treated", so the A/B lift **overstates** the GTE. On a content platform, creators compete
for a fixed amount of viewer attention: a ranking change that boosts treated creators' views takes them from
control creators.

**Positive spillover: networks.** A sharing feature helps the user who has it *and* their friends. Under
user-level randomization treated and control users have the same share of treated friends, so the spillover
is in both arms and cancels: the A/B lift **understates** the GTE.

## Designs that fix it

| Design | Randomize | Removes interference that runs | Cost |
| --- | --- | --- | --- |
| Cluster randomization | cities, markets, schools | within a cluster | effective `n` = number of clusters |
| Graph cluster randomization | friend communities found by graph clustering | along edges inside a community | edges cut between communities still leak |
| Switchback | time slots (e.g. hour × city) | within a time slot | carry-over between slots; needs slots longer than the dynamics |
| Two-sided / bipartite | users *and* creators (or buyers and sellers) | can measure both sides' spillovers | more complex analysis |

Cluster randomization is the split plot of [11](../../11-split-plot-and-repeated-measures/): the cluster is the
whole plot and its mean is the unit of analysis (or use the cluster-robust SEs of
[12](../../12-variance-reduction-ancova-cuped-cupac/)).

A cheap diagnostic: run the same change at two treatment shares (say 10% and 50%). Without interference the
lift does not depend on the share; with it, it does.

## Code in this folder

| File | What it does |
| --- | --- |
| [`interference.py`](interference.py) | a marketplace with fixed supply per city (user vs city randomization); a social network of communities with friend spillover (user vs community randomization, 200 replicates) |

```bash
python 14-online-ab-testing/04-interference/interference.py    # ~1 s
```

**Marketplace, 200 cities × 500 users, supply covers 80% of baseline demand, treatment raises each user's
demand by 20%.** The global effect is +0.054 bookings per user (+9.1%).

| Design | estimate (SE) | bias |
| --- | --- | --- |
| user-randomized 50/50 | +0.109 (0.006) | **+0.055: 2× the GTE** |
| city-randomized 50/50 | +0.059 (0.028) | +0.006 |

**Network, 20 000 users in 400 communities of 50, 91% of friendships inside a community.** Own effect 0.10,
spillover 0.20 × share of treated friends, so the GTE is 0.30. Over 200 replicates:

| Design | mean estimate | sd | mean SE | 95% CI covers the GTE |
| --- | --- | --- | --- | --- |
| user-randomized | 0.100 | 0.014 | 0.014 | **0.00** |
| community-randomized | 0.283 | 0.013 | 0.014 | 0.77 |

User randomization measures only the own effect, confidently. Community randomization recovers 94% of the GTE;
the rest leaks through the 9% of friendships that cross communities.

## Knowledge gap

**What this folder leaves out**

- Exposure mappings and estimators that model the spillover directly (Aronow & Samii 2017, *Annals of Applied
  Statistics*), and Horvitz-Thompson estimators for graph cluster designs.
- Budget-split and auction designs for ads marketplaces (Liu et al. 2021).
- Carry-over and the choice of switchback length.

**Prerequisites to shore up**

- Potential outcomes and SUTVA; [11 Split-plot](../../11-split-plot-and-repeated-measures/) for two error strata.

**Open questions / further study**

- How to trade bias (small clusters leak) against variance (big clusters are few)? Ugander et al. (2013);
  Bajari et al. (2023).

## Connections

- ← [09 Randomization](../../09-randomization-blocking-replication/): the unit of randomization defines what is
  estimated.
- ← [11 Split-plot](../../11-split-plot-and-repeated-measures/) and [12](../../12-variance-reduction-ancova-cuped-cupac/):
  the analysis of cluster-randomized tests.
- ↔ [14.05 Surrogate index](../05-metric-alignment-surrogate-index/): creator-side spillovers of a feed change
  are a path from `W` to long-term outcomes that user-level surrogates do not see.
