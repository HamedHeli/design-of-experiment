"""Metrics for search and recommendation A/B tests, and how they disagree. Not in the STAT 404 notes.

The problem
    A search or recommendation change is judged on many metrics at once. They are not independent views
    of "quality": they are produced by the same user behaviour, so a change that moves one in the good
    direction can move another in the bad direction. The classic case is a higher click-through rate (CTR)
    alongside more query reformulation, shorter dwell time and lower downstream conversion.

Model used here (one row per user, summed over the user's search tasks)
    Each user has K ~ Poisson(rate_i) search tasks (intents); rate_i is heavy-tailed across users.
    Each task takes up to 3 queries. On each query
        lure        ~ Bernoulli(bait)                      an eye-catching but off-target result or suggestion
                                                           takes the click; the user bounces back from it
        relevant    ~ Bernoulli(rel)                       is the top result good for this intent?
        inline      ~ Bernoulli(inline) if relevant        answered on the results page, no click needed
        click       =  lure, or Bernoulli(0.70 | relevant), or Bernoulli(0.30 | not relevant)
        dwell (s)   ~ LogNormal(log 60, 0.8) if relevant and not lure, else LogNormal(log 8, 0.7)
        satisfied   =  inline  or  (click and dwell >= 30 s)          ("long click" = good click)
        reformulate ~ Bernoulli(0.05 if satisfied else 0.60); if so, the task gets another query
    A satisfied task converts (purchase, sign-up...) with probability 0.10, an unsatisfied one with 0.01.
    `bait` is the share of queries on which a click-attractive but unhelpful item wins the click.

Every metric is a ratio of per-user sums (clicks / queries, long clicks / clicks, ...), and the user is the
randomization unit, so the SE comes from the delta method (14.01), not from treating queries as independent.

Run:  python 14-online-ab-testing/08-metrics-search-and-recommendations/metrics.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats

LONG_CLICK_S = 30.0          # a click with dwell >= 30 s counts as a "long" (good) click
SHORT_CLICK_S = 10.0         # a click with dwell < 10 s is a "short" click: the user bounced back (pogo-sticking)

CONTROL = dict(rel=0.60, bait=0.0, inline=0.0)
SCENARIOS = {
    "A: clickbait snippets": dict(rel=0.60, bait=0.15, inline=0.0),
    "B: answers on the results page": dict(rel=0.60, bait=0.0, inline=0.30),
    "C: genuinely better ranking": dict(rel=0.66, bait=0.0, inline=0.0),
}

FIELDS = ("users", "tasks", "queries", "clicks", "long_clicks", "short_clicks", "dwell", "reformulations",
          "abandoned", "successes", "conversions")

# name: (numerator, denominator, role, good direction)   direction +1 = up is good, 0 = ambiguous
METRICS = {
    "CTR (clicks / query)":              ("clicks", "queries", "driver", +1),
    "long-click rate (/ query)":         ("long_clicks", "queries", "driver", +1),
    "good-click share (long / clicks)":  ("long_clicks", "clicks", "diagnostic", +1),
    "short-click share (pogo / clicks)": ("short_clicks", "clicks", "diagnostic", -1),
    "mean dwell per click (s)":          ("dwell", "clicks", "diagnostic", 0),
    "reformulation rate (/ query)":      ("reformulations", "queries", "driver", -1),
    "abandonment rate (/ query)":        ("abandoned", "queries", "diagnostic", 0),
    "queries per task":                  ("queries", "tasks", "diagnostic", -1),
    "task success rate":                 ("successes", "tasks", "goal", +1),
    "conversions per user":              ("conversions", "users", "goal", +1),
    "queries per user":                  ("queries", "users", "diagnostic", 0),
}


def simulate_users(rng, rate, p, max_queries=3):
    """Per-user sums of the FIELDS for users with task rates `rate`, under parameters p (rel, bait, inline)."""
    n = rate.size
    k = rng.poisson(rate)
    user = np.repeat(np.arange(n), k)                      # one entry per task
    out = {f: np.zeros(n) for f in FIELDS}
    out["users"][:] = 1.0
    out["tasks"] = k.astype(float)
    open_ = np.ones(user.size, bool)
    done = np.zeros(user.size, bool)
    for _ in range(max_queries):
        u = user[open_]
        m = u.size
        lure = rng.random(m) < p["bait"]
        rel = ~lure & (rng.random(m) < p["rel"])
        inline = rel & (rng.random(m) < p["inline"])
        click = lure | (~inline & (rng.random(m) < np.where(rel, 0.70, 0.30)))
        dwell = np.where(rel, rng.lognormal(np.log(60), 0.8, m), rng.lognormal(np.log(8), 0.7, m)) * click
        long_ = click & (dwell >= LONG_CLICK_S)
        sat = inline | long_
        reform = rng.random(m) < np.where(sat, 0.05, 0.60)
        for f, v in (("queries", 1.0), ("clicks", click), ("long_clicks", long_),
                     ("short_clicks", click & (dwell < SHORT_CLICK_S)), ("dwell", dwell),
                     ("reformulations", reform), ("abandoned", ~click & ~reform)):
            out[f] += np.bincount(u, np.broadcast_to(np.asarray(v, float), (m,)), n)
        idx = np.flatnonzero(open_)
        done[idx[sat]] = True
        open_[idx[~reform]] = False
    out["successes"] = np.bincount(user, done.astype(float), n)
    conv = rng.random(user.size) < np.where(done, 0.10, 0.01)
    out["conversions"] = np.bincount(user, conv.astype(float), n)
    return out


def ratio_delta(c, v):
    """sum(c) / sum(v) and its delta-method SE, with users as the independent units (see 14.01)."""
    n = len(c)
    r = c.sum() / v.sum()
    vb = v.mean()
    var = (np.var(c, ddof=1) - 2 * r * np.cov(c, v)[0, 1] + r * r * np.var(v, ddof=1)) / (n * vb * vb)
    return r, np.sqrt(var)


def compare(ctrl, trt, num, den):
    """Control value, treatment value, difference, its SE, relative lift and two-sided p."""
    rc, sc = ratio_delta(ctrl[num], ctrl[den])
    rt, st = ratio_delta(trt[num], trt[den])
    d, se = rt - rc, np.hypot(sc, st)
    return dict(ctrl=rc, trt=rt, diff=d, se=se, rel=d / rc, p=2 * stats.norm.sf(abs(d / se)))


def metric_table(ctrl, trt, metrics=METRICS):
    return {name: dict(compare(ctrl, trt, num, den), role=role, good=good)
            for name, (num, den, role, good) in metrics.items()}


def user_rates(rng, n):
    """Heavy-tailed task rate per user (mean 4 tasks in the test period)."""
    return rng.gamma(0.8, 5.0, n)


def arrow(row):
    if row["p"] >= 0.05:
        return "  ·"
    up = row["diff"] > 0
    verdict = "" if row["good"] == 0 else (" ok" if up == (row["good"] > 0) else " !!")
    return ("  ↑" if up else "  ↓") + verdict


def demo():
    rng = np.random.default_rng(148)
    n = 100_000
    ctrl = simulate_users(rng, user_rates(rng, n), CONTROL)
    print(f"{n:,} users per arm; ↑/↓ = significant at 0.05, '!!' = moved in the bad direction, · = not significant\n")
    for name, p in SCENARIOS.items():
        trt = simulate_users(rng, user_rates(rng, n), p)
        print(f"{name}   (rel {p['rel']}, bait {p['bait']}, inline {p['inline']})")
        print(f"   {'metric':<36}{'role':<12}{'control':>9}{'treatment':>11}{'lift':>9}{'p':>10}")
        for m, r in metric_table(ctrl, trt).items():
            print(f"   {m:<36}{r['role']:<12}{r['ctrl']:>9.3f}{r['trt']:>11.3f}{r['rel']:>+9.1%}{r['p']:>10.1e}{arrow(r)}")
        print()


if __name__ == "__main__":
    demo()
