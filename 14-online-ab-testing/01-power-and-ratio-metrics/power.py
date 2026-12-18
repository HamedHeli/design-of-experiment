"""Power, minimum detectable effect and ratio metrics for online A/B tests. Not in the STAT 404 notes.

Sample size and MDE (two-sided z-test, two arms with shares q and 1 - q of N users)
    Var(diff) = sigma^2 / (q N) + sigma^2 / ((1 - q) N) = sigma^2 / (q (1 - q) N)
    MDE       = (z_{1-alpha/2} + z_{power}) * sigma / sqrt(q (1 - q) N)
    N         = (z_{1-alpha/2} + z_{power})^2 sigma^2 / (q (1 - q) MDE^2)
    50/50 minimizes N (q(1-q) = 1/4); a 5% treatment needs 1 / (4 * 0.05 * 0.95) = 5.3x the users.
    Variance reduction by a factor (1 - rho^2) (CUPED, folder 12) cuts N by the same factor.

Ratio metrics (per-user randomization, metric defined per page view / session)
    CTR = sum clicks / sum views. The analysis unit (view) is not the randomization unit (user): views of
    one user are correlated, so the naive binomial SE sqrt(p (1 - p) / views) is too small.
    Delta method on per-user totals (C_i, V_i):
        R = Cbar / Vbar,
        Var(R) ~= [Var(C) - 2 R Cov(C, V) + R^2 Var(V)] / (n Vbar^2)
    (the cluster-robust SE of folder 01 with users as clusters, in closed form).

Run:  python 14-online-ab-testing/01-power-and-ratio-metrics/power.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _z(alpha, power):
    return stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)


def mde(sigma, n_total, q=0.5, alpha=0.05, power=0.8):
    """Minimum detectable absolute effect for N users split q : 1 - q."""
    return _z(alpha, power) * sigma / np.sqrt(q * (1 - q) * n_total)


def n_total(sigma, effect, q=0.5, alpha=0.05, power=0.8, var_reduction=0.0):
    """Total users needed to detect an absolute effect with the given power."""
    return int(np.ceil(_z(alpha, power) ** 2 * sigma ** 2 * (1 - var_reduction) / (q * (1 - q) * effect ** 2)))


def power_at(effect, sigma, n_total_, q=0.5, alpha=0.05):
    se = sigma / np.sqrt(q * (1 - q) * n_total_)
    za = stats.norm.ppf(1 - alpha / 2)
    return stats.norm.sf(za - effect / se) + stats.norm.cdf(-za - effect / se)


# --- ratio metrics ---------------------------------------------------------------------------------
def ratio_delta(c, v):
    """Ratio sum(c) / sum(v) over users and its delta-method SE (users are the independent units)."""
    n = len(c)
    cb, vb = c.mean(), v.mean()
    r = cb / vb
    cov = np.cov(c, v, ddof=1)
    var = (cov[0, 0] - 2 * r * cov[0, 1] + r ** 2 * cov[1, 1]) / (n * vb ** 2)
    return r, np.sqrt(var)


def ratio_naive(c, v):
    """Same ratio with the binomial SE that treats every view as independent (wrong)."""
    r = c.sum() / v.sum()
    return r, np.sqrt(r * (1 - r) / v.sum())


def simulate_ctr(rng, n_users, lift=0.0):
    """Users differ in how many items they view and in their own click propensity (Beta(2, 18), mean 10%)."""
    views = rng.geometric(1 / 20, size=n_users).astype(float)
    p_user = rng.beta(2, 18, size=n_users) * (1 + lift)
    clicks = rng.binomial(views.astype(int), np.clip(p_user, 0, 1)).astype(float)
    return clicks, views


def aa_false_positive_rate(rng, reps=2000, n_users=5000):
    """A/A tests on CTR: how often each SE rejects a true null at the 5% level."""
    rej = {"delta": 0, "naive": 0}
    for _ in range(reps):
        c1, v1 = simulate_ctr(rng, n_users)
        c0, v0 = simulate_ctr(rng, n_users)
        for name, f in (("delta", ratio_delta), ("naive", ratio_naive)):
            r1, s1 = f(c1, v1)
            r0, s0 = f(c0, v0)
            rej[name] += abs(r1 - r0) / np.hypot(s1, s0) > 1.96
    return {k: v / reps for k, v in rej.items()}


def demo():
    rng = np.random.default_rng(141)
    p = 0.40
    sigma = np.sqrt(p * (1 - p))
    print("D60 retention 40% (sigma = 0.49): MDE at 80% power, alpha 0.05, 50/50 split")
    for N in (10_000, 100_000, 1_000_000, 10_000_000, 100_000_000):
        print(f"  N = {N:>11,}: MDE {100 * mde(sigma, N):.3f} pp  ({100 * mde(sigma, N) / p:.2f}% relative)")

    print("\nusers needed to detect +0.2 pp on 40% retention:")
    for q in (0.5, 0.2, 0.05, 0.01):
        print(f"  treatment share {q:>4}: N = {n_total(sigma, 0.002, q):>12,}")
    print(f"  50/50 with CUPED, rho^2 = 0.3: N = {n_total(sigma, 0.002, var_reduction=0.3):>12,}")

    print("\npower curve, N = 1,000,000, 50/50:")
    for eff in (0.0005, 0.001, 0.002, 0.003, 0.004):
        print(f"  true effect {100 * eff:.2f} pp: power {power_at(eff, sigma, 1_000_000):.2f}")

    c, v = simulate_ctr(rng, 20_000)
    r, sd = ratio_delta(c, v)
    _, sn = ratio_naive(c, v)
    print(f"\nCTR over 20,000 users ({v.sum():,.0f} views): {r:.4f}, delta-method SE {sd:.5f}, "
          f"naive per-view SE {sn:.5f} (ratio {sd / sn:.2f})")
    fp = aa_false_positive_rate(rng)
    print(f"A/A tests on CTR, 2000 reps: false positive rate delta {fp['delta']:.3f}, naive {fp['naive']:.3f}")


if __name__ == "__main__":
    demo()
