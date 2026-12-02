"""Guardrail metrics, non-inferiority tests and staged ramps. Not in the STAT 404 notes.

Guardrails
    The goal metric decides whether a change is good; guardrail metrics (crash rate, latency, revenue,
    unsubscribes, creator uploads...) protect what must not get worse. "Not significantly worse" is NOT
    evidence of "not worse": an underpowered test of harm almost always passes. The right test is
    non-inferiority with a margin m > 0 (the largest harm we accept):
        H0: Delta <= -m   (harm of at least m)   vs   H1: Delta > -m
        pass if the one-sided (1 - alpha) lower confidence bound  Delta_hat - z_{1-alpha} SE  >  -m.
    With many guardrails, either accept more false alarms or control them (Holm). A false alarm costs a
    delayed launch; a missed harm costs much more, so guardrails usually use alpha and m chosen per metric.

Ramping
    Exposure is raised in stages (1% -> 5% -> 25% -> 50% -> 100%). Early stages catch large harms (bugs,
    crashes) while few users are exposed; later stages have the power to measure the goal metric. At each
    stage a one-sided test of harm can stop the ramp. The simulation compares the user-days exposed to a
    harmful change, and the chance a good change survives, under a ramp vs going straight to 50%.

Run:  python 14-online-ab-testing/07-guardrails-and-ramping/guardrails.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def non_inferiority(d, se, margin, alpha=0.05):
    """Lower (1 - alpha) one-sided bound and whether it clears -margin."""
    lower = d - stats.norm.ppf(1 - alpha) * se
    return lower, bool(lower > -margin)


def harm_test_p(d, se):
    """Two-sided p-value of the plain 'is it worse?' test (the wrong guardrail test)."""
    return 2 * stats.norm.sf(abs(d / se))


def holm(pvals, alpha=0.05):
    """Holm step-down: boolean array of rejections controlling the family-wise error rate."""
    p = np.asarray(pvals)
    order = np.argsort(p)
    rej = np.zeros(p.size, bool)
    for rank, i in enumerate(order):
        if p[i] > alpha / (p.size - rank):
            break
        rej[i] = True
    return rej


DEFAULT_STAGES = ((0.01, 1), (0.05, 2), (0.25, 3), (0.50, 7))      # (treatment share, days)


def ramp(rng, effect, sigma=1.0, daily_users=1_000_000, stages=DEFAULT_STAGES, alpha_stage=0.01, reps=20_000):
    """Simulate a staged ramp on a guardrail metric (per-user daily value, sd sigma).
    At the end of each stage, stop if the one-sided test of harm (Delta < 0) rejects at alpha_stage.
    Users are assigned freshly each stage (each stage is its own test). Returns
    P(stopped at each stage), P(ramp completes), and mean treated user-days."""
    zc = stats.norm.ppf(1 - alpha_stage)
    alive = np.ones(reps, bool)
    stop_at = np.full(reps, -1)
    exposure = np.zeros(reps)
    for k, (q, days) in enumerate(stages):
        n = daily_users * days                                  # user-days in this stage
        se = sigma * np.sqrt(1 / (q * n) + 1 / ((1 - q) * n))
        d = rng.normal(effect, se, reps)
        exposure[alive] += q * n
        stop = alive & (d / se < -zc)
        stop_at[stop] = k
        alive &= ~stop
    return {"p_stop": [(stop_at == k).mean() for k in range(len(stages))],
            "p_complete": alive.mean(), "exposure": exposure.mean()}


def demo():
    rng = np.random.default_rng(147)
    print("1. 'no significant harm' vs non-inferiority (margin 1% of a mean of 1.0, sd 1.0, true harm -1.5%)")
    for n in (2_000, 20_000, 200_000):
        se = np.sqrt(2 / n)
        reps = 20_000
        d = rng.normal(-0.015, se, reps)
        pass_naive = (harm_test_p(d, se) > 0.05).mean()
        pass_ni = (d - 1.645 * se > -0.01).mean()
        print(f"   n per arm {n:>7,}: passes 'not significantly worse' {pass_naive:.2f}, passes non-inferiority {pass_ni:.3f}")

    print("\n2. ten guardrails, no true harm on any: chance at least one flags at alpha 0.05")
    reps = 20_000
    p = 2 * stats.norm.sf(np.abs(rng.standard_normal((reps, 10))))
    print(f"   uncorrected {(p < 0.05).any(axis=1).mean():.3f}, Holm {np.mean([holm(r).any() for r in p[:5000]]):.3f}")

    print("\n3. staged ramp 1% (1 day) -> 5% (2) -> 25% (3) -> 50% (7) vs 50% from day 1, same check days (1, 3, 6, 13)")
    print("   guardrail: per-user daily metric, sd 1; 1,000,000 users a day; stop if harm test p < 0.01")
    straight = tuple((0.50, days) for _, days in DEFAULT_STAGES)
    print(f"   {'true effect':>12}  {'plan':<9}{'stops at check 1-4':<36}{'completes':>10}{'treated user-days':>19}")
    for eff in (-0.02, -0.005, -0.002, 0.0, 0.002):
        for name, st in (("ramp", DEFAULT_STAGES), ("50% now", straight)):
            r = ramp(rng, eff, stages=st)
            stops = ", ".join(f"{x:.2f}" for x in r["p_stop"])
            print(f"   {eff:>12}  {name:<9}{stops:<36}{r['p_complete']:>10.3f}{r['exposure'] / 1e6:>17.2f} M")


if __name__ == "__main__":
    demo()
