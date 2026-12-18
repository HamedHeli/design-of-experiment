"""Trustworthiness checks: sample ratio mismatch (SRM) and A/A tests. Not in the STAT 404 notes.

Sample ratio mismatch
    The design says each user goes to treatment with probability q. The observed counts (n_T, n_C) are
    then Binomial(n, q) and a chi-square goodness-of-fit test (1 df) checks the split:
        X^2 = sum_k (n_k - n q_k)^2 / (n q_k)
    With millions of users even a 50.2 / 49.8 split can be overwhelming evidence that something removed
    or added users in one arm (a crash, a redirect, a bot filter, a logging change). When users are lost
    selectively, the remaining arms are no longer comparable and every metric is biased; the fix is to find
    the cause, not to reweight. Use a strict threshold (p < 0.001 is common) because the check runs on
    every experiment.

A/A tests
    Run the full pipeline with two identical arms. Over many A/A tests the p-values must be Uniform(0, 1);
    a pile-up near 0 means the SE is too small (wrong unit of analysis, ratio metric without the delta
    method, ignored clustering), a pile-up near 1 means it is too large.

Run:  python 14-online-ab-testing/02-trustworthiness-srm-and-aa/srm.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def srm_test(counts, shares=None):
    """Chi-square goodness-of-fit for the assignment counts. Returns (chi2, p)."""
    counts = np.asarray(counts, float)
    shares = np.full(len(counts), 1 / len(counts)) if shares is None else np.asarray(shares, float)
    exp = counts.sum() * shares
    chi2 = float(((counts - exp) ** 2 / exp).sum())
    return chi2, float(stats.chi2.sf(chi2, len(counts) - 1))


def simulate_with_crash(rng, n, crash_rate=0.0, true_lift=0.0):
    """Sessions per user. Treatment crashes on an old app version used by low-engagement users, and a
    crashed user never logs an exposure, so they silently drop out of the treatment arm."""
    old_app = rng.random(n) < 0.15
    engagement = rng.gamma(2.0, 2.0, size=n) * np.where(old_app, 0.5, 1.0)
    w = (rng.random(n) < 0.5).astype(int)
    y = rng.poisson(engagement * (1 + true_lift * w)).astype(float)
    logged = ~((w == 1) & old_app & (rng.random(n) < crash_rate))
    return y[logged], w[logged]


def welch(y, w):
    a, b = y[w == 1], y[w == 0]
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return d, se, 2 * stats.norm.sf(abs(d / se))


def aa_pvalues(rng, reps=1000, n=4000, clustered_naive=False):
    """p-values of A/A tests. Users have 10 sessions each sharing a user effect; clustered_naive=True
    analyses sessions as if independent (the wrong unit of analysis)."""
    p = np.empty(reps)
    for r in range(reps):
        w = (rng.random(n) < 0.5).astype(int)
        u = rng.normal(0, 1, n)
        if clustered_naive:
            y = (u[:, None] + rng.normal(0, 1, (n, 10))).ravel()
            p[r] = welch(y, np.repeat(w, 10))[2]
        else:
            y = u + rng.normal(0, 1, (n, 10)).mean(axis=1)
            p[r] = welch(y, w)[2]
    return p


def demo():
    rng = np.random.default_rng(142)
    print("SRM: how big a split imbalance is significant at p < 0.001?")
    for n in (10_000, 100_000, 1_000_000, 10_000_000):
        # smallest treatment share (above 50%) that gives p < 0.001
        dev = stats.chi2.isf(0.001, 1) ** 0.5 * 0.5 / np.sqrt(n)
        print(f"  N = {n:>10,}: {100 * (0.5 + dev):.2f} / {100 * (0.5 - dev):.2f}")

    print("\na crash that drops low-engagement users from treatment (true effect 0, 1,000,000 users):")
    for crash in (0.0, 0.05, 0.2, 0.5):
        y, w = simulate_with_crash(rng, 1_000_000, crash)
        chi2, p = srm_test([(w == 1).sum(), (w == 0).sum()])
        d, se, pd = welch(y, w)
        print(f"  crash rate {crash:>4}: split {100 * w.mean():.2f}% treated, SRM p = {p:.2e}; "
              f"lift {d / y[w == 0].mean():+.2%} (p = {pd:.2e})")

    print("\nA/A tests, 1000 reps: share of p-values below 0.05 (should be 0.05) and KS test for uniformity")
    for naive in (False, True):
        pv = aa_pvalues(rng, clustered_naive=naive)
        label = "sessions as units (wrong)" if naive else "users as units"
        print(f"  {label:<26}: P(p < 0.05) = {(pv < 0.05).mean():.3f}, KS p = {stats.kstest(pv, 'uniform').pvalue:.3g}")


if __name__ == "__main__":
    demo()
