# 14.12 Two treatments at once: the 2×2 factorial geo design

**Not in the STAT 404 notes as an application; the design itself is [04](../../04-factorial-experiments/) and
[05](../../05-two-level-factorials/)** · part of [14 Online A/B testing](../README.md) · [back to the graph](../../README.md)

**What is learned:** how to measure two marketing treatments that run at the same time (billboards on top of a
digital campaign) with a 2×2 factorial over geos; which comparison answers which question (a simple effect, a
main effect, the interaction); why the interaction needs all four cells and four times the geos; and where
difference in differences fits (it is the **analysis**, not an alternative **design**).

## The question

> The company already runs digital ads and wants to add billboards. How do you measure the effect of the
> billboards when both campaigns run at the same time, and can you tell whether seeing both works better than
> either alone?

**Answer: a 2×2 factorial geo design.** Billboards cannot be randomized to users (everyone in a city sees
them), so the unit is the geo (city, DMA, region; [14.10](../10-geo-experiments-clustered-variance/)). Randomize
geos to four cells:

| Cell | Billboards | Digital ads | Role |
| --- | --- | --- | --- |
| **A** | ✓ | ✓ | both |
| **B** | | ✓ | digital only (business as usual) |
| **C** | ✓ | | billboards only (if possible) |
| **D** | | | neither: pure control |

| Comparison | What it measures |
| --- | --- |
| **A − B** | the **incremental lift of billboards on top of the digital campaign**: the question the business asked |
| **C − D** | the lift of billboards on their own |
| **B − D** | the lift of digital on its own |
| **(A − B) − (C − D)** | the **interaction**: do billboards work better with digital (synergy, > 0) or does one make the other partly redundant (overlap, < 0)? |
| **½[(A − B) + (C − D)]** | the billboard **main effect**, averaged over digital on and off |

```mermaid
flowchart LR
    D["D · neither"] -- "digital alone<br/>B − D" --> B["B · digital"]
    D -- "billboards alone<br/>C − D" --> C["C · billboards"]
    B -- "billboards on top of digital<br/>A − B" --> A["A · both"]
    C -- "digital on top of billboards<br/>A − C" --> A
```

The interaction is the difference between the two horizontal arrows: (A − B) − (C − D) = (A − C) − (B − D).

### Two corrections to the textbook answer

1. **A vs B is a *conditional* effect, not "the" billboard effect.** It is the billboard lift *when digital
   runs*. On its own it says nothing about interaction: with τ_b the billboard effect alone and τ_bd the
   interaction, A − B = τ_b + τ_bd. **Checking the interaction needs all four cells.** Without C there is no
   C − D, and τ_b and τ_bd cannot be separated (the last block of the script). Without D there is no baseline
   for digital either.
   If the business only ever plans to run billboards *with* digital, A − B is exactly the number it needs and
   the three-cell design A, B, D (or even just A, B) is enough. If it might cut digital, or wants to know
   whether the channels reinforce each other, it needs C.
2. **Difference in differences is the analysis, not an alternative design.** DiD compares the *change* from
   a pre-period to the test period between cells: (Ā_post − Ā_pre) − (B̄_post − B̄_pre). It removes the huge,
   persistent differences between cities (New York vs Boise) and is used *with* the randomized 2×2, not instead
   of it. Without randomization, DiD is a quasi-experiment that rests on parallel trends; with it, DiD is just a
   variance reduction, and ANCOVA (regressing the post value on the pre value, i.e. CUPED for geos,
   [12](../../12-variance-reduction-ancova-cuped-cupac/)) is never worse.

## The design arithmetic: why the interaction is expensive

With `m` geos per cell and outcome SD `σ` per geo, each cell mean has variance `σ²/m`. A contrast
`Σ w_c ȳ_c` has SE `σ √(Σ w_c² / m)`:

| Contrast | weights (A, B, C, D) | SE in units of σ/√m | Geos for 80% power at a 3% effect* |
| --- | --- | --- | --- |
| main effect (factorial average) | ½, −½, ½, −½ | **1.00** | 144 |
| simple effect A − B | 1, −1, 0, 0 | 1.41 | 288 |
| interaction (A − B) − (C − D) | 1, −1, −1, 1 | **2.00** | 576 |

\* with σ = 0.064 for the DiD outcome in the simulation; total geos over four equal cells.

- **Factorial efficiency** ([05](../../05-two-level-factorials/)): if there is no interaction, the main effect
  uses all four cells and needs **half the geos** of A − B for the same precision. Two questions for the price
  of one, which is the reason the course recommends factorials over one-factor-at-a-time.
- **The interaction costs 4× the main effect.** Detecting an interaction as large as the main effect needs
  four times the geos. With 80 geos (20 per cell) the simulation detects a 3-point interaction only 19% of the
  time. Size the test for the question that matters: if the interaction is the point, plan for it, or accept
  that "no significant interaction" means "not measured", not "none".
- **Geo count is the budget.** There are ~210 US DMAs. Anything beyond a main effect usually needs pooled
  outcomes, a longer test, or a bigger effect; CUPED/DiD and blocking (below) are what make it feasible.

## How to run it

1. **Pick geos and an outcome** (weekly sales or sign-ups per geo, log scale so effects read as % lifts).
   Collect at least as many pre-period weeks as test weeks.
2. **Block on pre-period size** (matched quadruplets: sort geos by pre-period sales, take them four at a time,
   randomize the four cells within each block, [03](../../03-randomized-blocks-and-two-way/),
   [14.10](../10-geo-experiments-clustered-variance/)). It keeps big and small cities balanced across cells.
3. **Hold out cleanly.** Digital ads must actually be off in C and D (geo-targeting exclusions), and
   billboards only in A and C. Leakage (commuters crossing borders, national TV) shrinks every contrast toward
   zero, so pick geos with little cross-border traffic (DMAs, not ZIP codes).
4. **Analyse per geo**: `log y_post − log y_pre` (DiD) or `log y_post` with `log y_pre` as a covariate
   (ANCOVA), on the four cell indicators; read the contrasts above; cluster-robust SEs at the geo level (one
   row per geo, so HC2), with few geos the t distribution or randomization inference (14.10).
5. **Report the simple effects, not only the main effects, when the interaction is not negligible.** A main
   effect averages over a level of digital (off) that may never happen in practice.

## Code in this folder

| File | What it does |
| --- | --- |
| [`factorial_geo.py`](factorial_geo.py) | 80 geos with a persistent size effect and geo-specific drift; blocked 2×2 assignment; post-only, DiD and ANCOVA estimates with HC2 SEs; all six contrasts with truth, bias and power over 400 replications for three scenarios (additive, synergy, overlap); geos needed per contrast; the three-cell design without C |

```bash
python 14-online-ab-testing/12-factorial-geo-design/factorial_geo.py    # ~1 s
```

The model: `log y_pre = μ_g + e`, `log y_post = μ_g + trend + slope_g + τ_b·billboards + τ_d·digital +
τ_bd·both + e`, with μ_g ~ N(0, 1) (city size), slope_g ~ N(0, 0.03), e ~ N(0, 0.04).

**DiD is the variance reduction.** On one data set (80 geos), the SE of A − B is **0.316** analysing the post
period alone, **0.021** with DiD and 0.021 with ANCOVA: city size is over 99% of the variance and the pre-period
removes it. (Post-only here ignores the blocks; analysing with block effects recovers much of the gain, which is
the same idea.)

80 geos, DiD, 400 replications (effects on the log scale, 0.03 ≈ 3%):

| Contrast | Additive: truth / power | Synergy: truth / power | Overlap: truth / power |
| --- | --- | --- | --- |
| billboards on top of digital, A − B | +0.030 / 30% | **+0.050** / 71% | **+0.005** / 6% |
| billboards alone, C − D | +0.030 / 34% | +0.020 / 15% | **+0.040** / 43% |
| digital alone, B − D | +0.050 / 70% | +0.050 / 68% | +0.050 / 66% |
| billboard main effect | +0.030 / 54% | +0.035 / 70% | +0.022 / 35% |
| interaction | 0 / 6% (false-positive rate) | +0.030 / 19% | −0.035 / 20% |

Every estimate is unbiased (mean estimate within 0.004 of the truth); the SE is 0.014 for main effects, 0.020
for simple effects and 0.029 for the interaction, the 1 : 1.41 : 2 of the table above.

- **Additive:** A − B = C − D, the interaction is zero, and the main effect is the most powerful way to read
  billboards (54% vs 30% power for A − B).
- **Synergy:** billboards add 5% with digital but only 2% alone. A − B is right for "add billboards to the
  current campaign", and would overstate a billboards-only plan by 2.5×.
- **Overlap:** billboards add nothing on top of digital (A − B ≈ 0) but lift sales 4% alone: they reach the
  same people. Reading only A − B would conclude "billboards don't work"; the C cell shows they do, just not
  in addition to digital. This is the case the C cell exists for.
- **Without C** (cells A, B, D; synergy): A − B = 0.050 is still estimated, and so is digital alone (B − D), but
  τ_b and τ_bd cannot be separated: whether 0.050 is "billboards work" or "billboards work only with digital"
  is unknowable.

## Problems → root causes

| Problem | Root cause | How to diagnose | What to do |
| --- | --- | --- | --- |
| A − B small, but the billboard vendor's case study shows a big lift | overlap (negative interaction): the vendor measured billboards alone (C − D) | include C; estimate the interaction | decide on A − B if digital stays on |
| "No significant interaction", so the team reports main effects | the interaction has twice the SE of a simple effect: 80 geos detect it ~20% of the time | the CI of the interaction, not its p-value | report simple effects too; size for the interaction if it matters |
| Huge SEs with the post-period alone | city size dwarfs the effect | the share of variance explained by the pre-period | DiD or ANCOVA on the pre-period; block on size |
| Effects in C and D look smaller than expected | contamination: digital still served in "off" geos, or people commute across borders | ad-server delivery logs per geo; border-geo sensitivity check | geo-targeting exclusions; larger geos (DMAs); drop or buffer border geos |
| DiD estimate moves when the pre-period window changes | geo-specific trends (pre-trends) or seasonality | placebo test on two pre-periods; event-study plot by week | longer pre-period; ANCOVA on several pre-weeks; randomization guards the bias, not the variance |

## Knowledge gap

**What this folder leaves out**

- **Time-based regression and synthetic control for geos** (Kerman, Wang & Vaver 2017; Abadie et al. 2010)
  when only a few geos can be treated.
- **Unequal allocation**: putting more geos in the cells that matter most (A and B) when C is costly.
- **Carry-over and ad stock**: billboard effects that build up and decay over weeks (adstock models, MMM).
- **More than two levels** (billboard density, digital spend): response surfaces instead of on/off.

**Prerequisites to shore up**

- Interactions and contrasts ([04](../../04-factorial-experiments/), [05](../../05-two-level-factorials/));
  blocking ([03](../../03-randomized-blocks-and-two-way/)); geo-level variance ([14.10](../10-geo-experiments-clustered-variance/));
  CUPED/ANCOVA ([12](../../12-variance-reduction-ancova-cuped-cupac/)).

**Open questions / further study**

- Vaver & Koehler (2011), "Measuring ad effectiveness using geo experiments", Google.
- Montgomery, *Design and Analysis of Experiments*, ch. 5–6 (factorial designs, interaction plots).
- Angrist & Pischke (2009), *Mostly Harmless Econometrics*, ch. 5 (difference in differences).

## Connections

- ← [04 Factorial experiments](../../04-factorial-experiments/) and [05 2-level factorials](../../05-two-level-factorials/): the same 2² design, with geos as the runs.
- ← [14.10 Geo experiments](../10-geo-experiments-clustered-variance/): why the geo is the unit and how many geos are needed.
- ↔ [12 CUPED/ANCOVA](../../12-variance-reduction-ancova-cuped-cupac/): DiD is CUPED with θ = 1; ANCOVA is CUPED with the best θ.
- ↔ [03 Randomized blocks](../../03-randomized-blocks-and-two-way/): matched quadruplets of geos.
- → [14.09 Mixed results](../09-mixed-results-playbook/): when A − B and C − D disagree, the interaction is the root cause.
