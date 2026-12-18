"""Peeking and sequential tests. Not in the STAT 404 notes.

The peeking problem
    A fixed-horizon z-test has a 5% false positive rate if you look ONCE, at the planned sample size.
    Dashboards show the p-value every day. Stopping the first time p < 0.05 is a different test: under H0
    the z-statistic path is a random walk, and the chance it ever crosses +-1.96 grows with every look
    (to 1 as the looks go to infinity, by the law of the iterated logarithm).

Fix 1: group sequential boundaries (Pocock 1977; O'Brien & Fleming 1979)
    Plan K looks at information fractions t_k = k / K and use boundaries c_k with
    P(|Z_k| >= c_k for some k | H0) = alpha.
        Pocock:            c_k = c                (flat: easy early stops, larger final critical value)
        O'Brien-Fleming:   c_k = c * sqrt(K / k)  (very strict early, ~1.96-2.0 at the end)
    The constant c is found here by simulating the joint null distribution of (Z_1, ..., Z_K), which is that
    of a scaled Brownian motion: Cov(Z_j, Z_k) = sqrt(t_j / t_k). (Lan-DeMets alpha spending generalizes this to
    unplanned look times.)

Fix 2: always-valid p-values, mixture SPRT (Robbins 1970; Johari, Koomen, Pekelis & Walsh 2017, Optimizely)
    With estimate d_n ~ N(theta, V_n) and a N(0, tau^2) mixing prior on theta, the likelihood ratio
        Lambda_n = sqrt(V_n / (V_n + tau^2)) * exp( tau^2 d_n^2 / (2 V_n (V_n + tau^2)) )
    is a nonnegative martingale under H0, so by Ville's inequality P(sup_n Lambda_n >= 1/alpha) <= alpha:
    you may look after every user and stop whenever Lambda_n >= 1/alpha. The always-valid p-value is
    p_n = min(1, min_{m <= n} 1 / Lambda_m). Price: less power than a fixed test at the planned horizon.

Run:  python 14-online-ab-testing/03-peeking-and-sequential-tests/sequential.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def z_paths(rng, reps, looks, n_per_look, effect=0.0, sigma=1.0):
    """z-statistics at each look for `reps` two-arm experiments with n_per_look new users per arm per look.
    Simulated from per-look sufficient statistics (sums of Normal outcomes)."""
    sd_sum = sigma * np.sqrt(n_per_look)
    s1 = np.cumsum(rng.normal(effect * n_per_look, sd_sum, (reps, looks)), axis=1)
    s0 = np.cumsum(rng.normal(0.0, sd_sum, (reps, looks)), axis=1)
    n = n_per_look * np.arange(1, looks + 1)
    d = (s1 - s0) / n
    v = 2 * sigma ** 2 / n
    return d, v, d / np.sqrt(v)


def group_sequential_constant(K, alpha=0.05, kind="obf", reps=400_000, seed=0):
    """c such that P(exists k: |Z_k| >= c * w_k) = alpha, w_k = sqrt(K/k) (OBF) or 1 (Pocock)."""
    rng = np.random.default_rng(seed)
    z = np.cumsum(rng.standard_normal((reps, K)), axis=1) / np.sqrt(np.arange(1, K + 1))
    w = np.sqrt(K / np.arange(1, K + 1)) if kind == "obf" else np.ones(K)
    return float(np.quantile(np.max(np.abs(z) / w, axis=1), 1 - alpha))


def boundaries(K, alpha=0.05, kind="obf"):
    c = group_sequential_constant(K, alpha, kind)
    return c * (np.sqrt(K / np.arange(1, K + 1)) if kind == "obf" else np.ones(K))


def msprt_lambda(d, v, tau):
    return np.sqrt(v / (v + tau ** 2)) * np.exp(tau ** 2 * d ** 2 / (2 * v * (v + tau ** 2)))


def always_valid_p(d, v, tau):
    """Running always-valid p-value along each path (last axis = time)."""
    return np.minimum(1.0, np.minimum.accumulate(1 / msprt_lambda(d, v, tau), axis=-1))


def evaluate(d, v, z, bounds, tau, alpha=0.05):
    """Rejection rate and mean stopping look for each procedure."""
    K = z.shape[1]
    out = {}

    def summarize(name, reject_at):                      # reject_at: (reps, K) boolean
        hit = reject_at.any(axis=1)
        stop = np.where(hit, reject_at.argmax(axis=1) + 1, K)
        out[name] = (hit.mean(), stop.mean())

    zc = stats.norm.ppf(1 - alpha / 2)
    final = np.zeros_like(z, dtype=bool)
    final[:, -1] = np.abs(z[:, -1]) >= zc
    summarize("fixed horizon (one look at the end)", final)
    summarize("peek every look at 1.96", np.abs(z) >= zc)
    summarize("Pocock boundaries", np.abs(z) >= bounds["pocock"])
    summarize("O'Brien-Fleming boundaries", np.abs(z) >= bounds["obf"])
    summarize("mSPRT always-valid p < 0.05", always_valid_p(d, v, tau) <= alpha)
    return out


def demo():
    rng = np.random.default_rng(143)
    K, n_per_look, reps = 14, 5_000, 20_000         # 14 daily looks, 5,000 new users per arm per day
    bounds = {"pocock": boundaries(K, kind="pocock"), "obf": boundaries(K, kind="obf")}
    print(f"{K} daily looks. Pocock: |z| >= {bounds['pocock'][0]:.3f} every day. "
          f"O'Brien-Fleming: day 1 {bounds['obf'][0]:.2f}, day 7 {bounds['obf'][6]:.2f}, day 14 {bounds['obf'][-1]:.3f}")

    print("\npeeking: false positive rate of 'stop at the first p < 0.05' by number of looks (A/A)")
    for looks in (1, 2, 5, 14, 30, 100):
        _, _, z = z_paths(rng, reps, looks, n_per_look)
        print(f"  {looks:>3} looks: {(np.abs(z) >= 1.96).any(axis=1).mean():.3f}")

    sigma = 1.0
    eff = 2.8 * np.sqrt(2 * sigma ** 2 / (K * n_per_look))      # ~80% power for the fixed test at day 14
    tau = eff                                                   # mixing sd set to the effect size of interest
    print(f"\nprocedures (true effect 0, then {eff:.4f} = 80% power for the fixed test at day 14), {reps:,} experiments")
    print(f"{'procedure':<38}{'H0: reject':>11}{'H1: reject':>12}{'mean stop day':>15}")
    r0 = evaluate(*z_paths(rng, reps, K, n_per_look), bounds, tau)
    r1 = evaluate(*z_paths(rng, reps, K, n_per_look, effect=eff), bounds, tau)
    for k in r0:
        print(f"{k:<38}{r0[k][0]:>11.3f}{r1[k][0]:>12.3f}{r1[k][1]:>15.1f}")


if __name__ == "__main__":
    demo()
