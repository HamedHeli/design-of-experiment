"""Mixed results: some metrics go up, others go down. What do you do? Not in the STAT 404 notes.

The problem
    An experiment on search recommendations comes back with CTR up and reformulation up, dwell time down
    and conversion roughly flat. Asking "which moved more?" is the wrong first move. Each metric's movement
    is a symptom; the decision needs the root cause. Before comparing metrics the analysis must check, in
    order:
        1. trust        sample ratio mismatch (SRM): if the split is off, every number below is suspect
        2. noise        statistical significance, corrected for the number of metrics looked at (Holm)
        3. size         the confidence interval against a practical threshold, not only p < 0.05
        4. time         novelty / primacy: does the lift in week 1 differ from week 2?
        5. mechanism    do the moved metrics tell one consistent story (see 14.08)?
        6. decision     by the goal metrics, with drivers and diagnostics as the explanation

Simulation
    Users and their behaviour come from 14.08 (metrics.py). The treatment is a new search recommendation
    module: a small real relevance gain (rel 0.60 -> 0.63) plus eye-catching suggestions that steal clicks
    (and bounce the user back) while they are new:
        bait(day) = 0.01 + 0.20 exp(-day / 3)                        (novelty that fades in a few days)
    All users enter on day 0, so exposure age = day. The test runs 14 days; metrics are computed per week.

Run:  python 14-online-ab-testing/09-mixed-results-playbook/mixed_results.py
"""

from __future__ import annotations

import importlib.util
import os

import numpy as np
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "ab_metrics", os.path.join(_HERE, "..", "08-metrics-search-and-recommendations", "metrics.py"))
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

TREATMENT_REL = 0.63


def bait_novelty(day, base=0.01, spike=0.20, lam=3.0):
    return base + spike * np.exp(-day / lam)


def simulate_weeks(rng, n, treated, days=14):
    """Per-user sums for week 1 (days 0-6) and week 2 (days 7-13); the same users both weeks."""
    rate = M.user_rates(rng, n) * 2 / days             # mean 8 tasks per user over the 14 days
    weeks = [{f: np.zeros(n) for f in M.FIELDS} for _ in range(days // 7)]
    for d in range(days):
        p = dict(M.CONTROL, rel=TREATMENT_REL, bait=bait_novelty(d)) if treated else M.CONTROL
        day = M.simulate_users(rng, rate, p)
        for f in M.FIELDS:
            if f != "users":
                weeks[d // 7][f] += day[f]
    for w in weeks:
        w["users"][:] = 1.0
    return weeks


def total(weeks):
    return {f: sum(w[f] for w in weeks) for f in weeks[0]}


def subset(arm, keep):
    return {f: v[keep] for f, v in arm.items()}


# 1. trust ---------------------------------------------------------------------------------------
def srm_test(n_treatment, n_control, share=0.5):
    """Chi-square goodness-of-fit test of the observed split against the designed one (see 14.02)."""
    obs = np.array([n_treatment, n_control], float)
    exp = obs.sum() * np.array([share, 1 - share])
    chi2 = ((obs - exp) ** 2 / exp).sum()
    return chi2, stats.chi2.sf(chi2, 1)


# 2. noise ---------------------------------------------------------------------------------------
def holm(pvals, alpha=0.05):
    """Holm step-down: which hypotheses are rejected with family-wise error <= alpha (see 14.07)."""
    p = np.asarray(pvals)
    order = np.argsort(p)
    reject = np.zeros(p.size, bool)
    for k, i in enumerate(order):
        if p[i] > alpha / (p.size - k):
            break
        reject[i] = True
    return reject


# 3. size ----------------------------------------------------------------------------------------
def classify(diff, se, threshold, significant=None):
    """Where the 95% CI sits relative to 0 and to +-threshold (the smallest change worth acting on)."""
    lo, hi = diff - 1.96 * se, diff + 1.96 * se
    sig = (lo > 0 or hi < 0) if significant is None else significant
    if not sig:
        return "flat: no meaningful change" if (lo > -threshold and hi < threshold) else "inconclusive: CI too wide"
    if abs(diff) < threshold:
        return "real but too small to matter"
    return "real and practically meaningful"


# 4. time ----------------------------------------------------------------------------------------
def novelty_check(r1, r2, good=0, z=1.96):
    """Lift in week 1 vs week 2. The weeks share users, so the lifts are positively correlated and the SE of
    their difference is at most hypot(se1, se2): using that bound makes the flag conservative.

    Novelty = the early lift was in the good direction and shrinks; primacy = the early lift was in the bad
    direction and recovers. One root cause (a novelty in clicks) can look like novelty on one metric and
    like primacy on another."""
    l1, l2 = r1["rel"], r2["rel"]
    se = np.hypot(r1["se"] / r1["ctrl"], r2["se"] / r2["ctrl"])
    if abs(l1 - l2) <= z * se:
        return "stable"
    if np.sign(l1) == np.sign(l2) and abs(l2) > abs(l1):
        return "growing (learning)"
    if good == 0:
        return "fading" if np.sign(l1) == np.sign(l2) else "sign flip"
    return "novelty (fading)" if l1 * good > 0 else "primacy (recovering)"


# 5 + 6. mechanism and decision -------------------------------------------------------------------
def analyse(ctrl_weeks, trt_weeks, threshold_rel=0.01, alpha=0.05):
    """The playbook: a row per metric with every check, and a decision on the goal metrics."""
    n_t, n_c = len(trt_weeks[0]["users"]), len(ctrl_weeks[0]["users"])
    srm_p = srm_test(n_t, n_c)[1]
    full = M.metric_table(total(ctrl_weeks), total(trt_weeks))
    w1 = M.metric_table(ctrl_weeks[0], trt_weeks[0])
    w2 = M.metric_table(ctrl_weeks[-1], trt_weeks[-1])
    names = list(full)
    reject = holm([full[m]["p"] for m in names], alpha)
    rows = {}
    for m, rej in zip(names, reject):
        r, s = full[m], w2[m]
        rows[m] = dict(
            role=r["role"], good=r["good"], lift=r["rel"], ci=(r["rel"] - 1.96 * r["se"] / r["ctrl"],
                                                               r["rel"] + 1.96 * r["se"] / r["ctrl"]),
            p=r["p"], holm=rej, size=classify(r["diff"], r["se"], threshold_rel * r["ctrl"], rej),
            lift_w1=w1[m]["rel"], lift_w2=s["rel"], time=novelty_check(w1[m], s, r["good"]),
            ci_w2=(s["rel"] - 1.96 * s["se"] / s["ctrl"], s["rel"] + 1.96 * s["se"] / s["ctrl"]),
            size_w2=classify(s["diff"], s["se"], threshold_rel * s["ctrl"]))
    return dict(srm_p=srm_p, rows=rows, decision=decide(srm_p, rows))


def decide(srm_p, rows, srm_alpha=0.001):
    if srm_p < srm_alpha:
        return "STOP: sample ratio mismatch. Find the root cause (logging, bot filter, crash) before reading any metric."
    goals = {m: r for m, r in rows.items() if r["role"] == "goal"}
    # judge goal metrics on the last week, after any novelty has worn off
    worse = [m for m, r in goals.items() if r["size_w2"].startswith("real") and r["lift_w2"] < 0]
    better = [m for m, r in goals.items() if r["size_w2"] == "real and practically meaningful" and r["lift_w2"] > 0]
    unclear = [m for m, r in goals.items() if r["size_w2"].startswith("inconclusive")]
    if worse:
        return f"DO NOT SHIP: goal metric(s) worse after novelty: {', '.join(worse)}."
    if better and not unclear:
        return (f"SHIP (and keep a holdout to confirm): goal metric(s) meaningfully better in week 2: {', '.join(better)}; "
                "the conflicting drivers are explained by the mechanism, not decisive.")
    if unclear:
        return f"EXTEND OR RERUN WITH MORE POWER: goal metric(s) inconclusive in week 2: {', '.join(unclear)}."
    return "NO MEANINGFUL GOAL CHANGE: do not ship on driver metrics alone (e.g. CTR); iterate on the design."


def print_report(rep):
    print(f"   SRM p = {rep['srm_p']:.2g}")
    print(f"   {'metric':<34}{'role':<11}{'lift (95% CI), 14 days':<29}{'Holm':<6}{'week 1':>8}{'week 2':>8}  {'week 1 vs 2':<22}{'size (14 days)'}")
    for m, r in rep["rows"].items():
        ci = f"{r['lift']:+.1%} ({r['ci'][0]:+.1%}, {r['ci'][1]:+.1%})"
        print(f"   {m:<34}{r['role']:<11}{ci:<29}{'yes' if r['holm'] else 'no':<6}"
              f"{r['lift_w1']:>+8.1%}{r['lift_w2']:>+8.1%}  {r['time']:<22}{r['size']}")
    print("   goal metrics in week 2:")
    for m, r in rep["rows"].items():
        if r["role"] == "goal":
            print(f"      {m:<31}{r['lift_w2']:+.1%} ({r['ci_w2'][0]:+.1%}, {r['ci_w2'][1]:+.1%})  {r['size_w2']}")
    print(f"   -> {rep['decision']}")


def demo():
    rng = np.random.default_rng(149)
    n = 100_000
    ctrl = simulate_weeks(rng, n, treated=False)
    trt = simulate_weeks(rng, n, treated=True)

    print("1. Search recommendations v2, 14 days, 100,000 users per arm, practical threshold 1% relative")
    print_report(analyse(ctrl, trt))

    print("\n2. Same data if week 1 had been the whole test")
    rep = analyse(ctrl[:1], trt[:1])
    for m in ("CTR (clicks / query)", "reformulation rate (/ query)", "task success rate", "conversions per user"):
        r = rep["rows"][m]
        print(f"   {m:<34}{r['lift']:+.1%} ({r['ci'][0]:+.1%}, {r['ci'][1]:+.1%})  {r['size']}")

    print("\n3. A logging bug: the new module drops the session logs of 30% of treated users who reformulate")
    print("   3+ times, so those users vanish from the treatment arm")
    struggled = total(trt)["reformulations"] >= 3
    keep = ~(struggled & (rng.random(n) < 0.3))
    rep = analyse(ctrl, [subset(w, keep) for w in trt])
    print(f"   users: treatment {keep.sum():,} vs control {n:,}")
    for m in ("CTR (clicks / query)", "reformulation rate (/ query)", "task success rate", "conversions per user"):
        r = rep["rows"][m]
        print(f"   {m:<34}lift {r['lift']:+.1%}")
    print(f"   SRM p = {rep['srm_p']:.2g}")
    print(f"   -> {rep['decision']}")


if __name__ == "__main__":
    demo()
