"""Novelty, primacy and other time dynamics in A/B tests. Not in the STAT 404 notes.

The problem
    A treatment's effect can change with how long a user has been exposed to it:
        novelty  : users explore a new feature because it is new; the lift fades (a 3-day spike)
        primacy  : users are used to the old experience; the change first hurts, then they adapt
    The launch decision needs the long-run (steady-state) effect tau_inf, but a 1-2 week test mostly sees
    users with short exposure. On top of that, weekly seasonality changes who is active on which day.

Model used here (per user-day)
    Y_{i,d} = mu_i + s(dow_d) + W_i * tau(a_{i,d}) + noise,   a = days since the user's first exposure
    tau(a)  = tau_inf + (tau_0 - tau_inf) * exp(-a / lam)
    Users enter the experiment on their first active day, so on calendar day d the treated users are a mix
    of exposure ages: the daily lift curve on a dashboard is a blend, not tau(a).

Analyses
    1. Cumulative lift by experiment day (what a dashboard shows): drifts down over the test.
    2. Lift by days since first exposure (cohort / exposure-age analysis): estimates tau(a) directly.
    3. Fit tau(a) and extrapolate tau_inf; or simply read the lift among users with a >= 7.
    A test stopped after 3 days reports roughly tau_0, not tau_inf. Longer tests, full weeks, exposure-age
    curves and long-term holdouts (see 05) are the remedies.

Run:  python 14-online-ab-testing/06-novelty-and-time-dynamics/novelty.py
"""

from __future__ import annotations

import numpy as np
from scipy import optimize


def tau_curve(a, tau0, tau_inf, lam):
    return tau_inf + (tau0 - tau_inf) * np.exp(-a / lam)


def simulate(rng, n=60_000, days=28, tau0=0.40, tau_inf=0.05, lam=3.0, p_active=0.6):
    """Long table of active user-days: user, day, w, age (days since first exposure), y."""
    mu = rng.normal(2.0, 1.0, n)
    w = (rng.random(n) < 0.5).astype(float)
    dow = np.array([0.0, -0.1, -0.1, -0.05, 0.1, 0.35, 0.3])     # weekend bump
    active = rng.random((n, days)) < p_active
    first = np.where(active.any(axis=1), active.argmax(axis=1), days)
    u, d = np.nonzero(active)
    age = d - first[u]
    y = mu[u] + dow[d % 7] + w[u] * tau_curve(age, tau0, tau_inf, lam) + rng.normal(0, 1, u.size)
    return u, d, w[u], age, y, w


def user_level_lift(u, w_rows, y, keep, n_users):
    """Lift on the per-user mean outcome over the user-days in `keep` (users are the units)."""
    s = np.bincount(u[keep], y[keep], n_users)
    c = np.bincount(u[keep], minlength=n_users)
    wu = np.bincount(u[keep], w_rows[keep], n_users) / np.maximum(c, 1)
    m = c > 0
    yb, wb = s[m] / c[m], wu[m]
    a, b = yb[wb == 1], yb[wb == 0]
    return a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


def lift_by_age(u, w_rows, age, y, n_users, max_age):
    """Lift among user-days at each exposure age a (each user has at most one row per age)."""
    out = []
    for a in range(max_age + 1):
        out.append(user_level_lift(u, w_rows, y, age == a, n_users))
    return np.array(out)


def fit_decay(ages, lifts, ses):
    p, cov = optimize.curve_fit(tau_curve, ages, lifts, p0=(lifts[0], lifts[-1], 2.0), sigma=ses,
                                absolute_sigma=True)
    return p, np.sqrt(np.diag(cov))


def demo():
    rng = np.random.default_rng(146)
    n, days = 60_000, 28
    tau0, tau_inf, lam = 0.40, 0.05, 3.0
    u, d, wr, age, y, w = simulate(rng, n, days, tau0, tau_inf, lam)
    print(f"novelty: tau(age) = {tau_inf} + ({tau0} - {tau_inf}) exp(-age / {lam}); {n:,} users, 60% active per day")

    print("\n1. cumulative lift on the dashboard (all user-days up to day d):")
    for dd in (3, 7, 14, 28):
        est, se = user_level_lift(u, wr, y, d < dd, n)
        print(f"   after {dd:>2} days: {est:.3f} (SE {se:.3f})")

    la = lift_by_age(u, wr, age, y, n, 20)
    print("\n2. lift by days since first exposure (exposure-age curve):")
    print("   age:  " + " ".join(f"{a:>6d}" for a in range(0, 21, 2)))
    print("   lift: " + " ".join(f"{la[a, 0]:6.3f}" for a in range(0, 21, 2)))
    print("   true: " + " ".join(f"{tau_curve(a, tau0, tau_inf, lam):6.3f}" for a in range(0, 21, 2)))

    p, se = fit_decay(np.arange(21), la[:, 0], la[:, 1])
    print(f"\n3. fitted decay: tau0 {p[0]:.3f} ({se[0]:.3f}), tau_inf {p[1]:.3f} ({se[1]:.3f}), "
          f"lam {p[2]:.2f} ({se[2]:.2f})  vs true {tau0}, {tau_inf}, {lam}")
    est, s = user_level_lift(u, wr, y, age >= 10, n)
    print(f"   lift among user-days with age >= 10: {est:.3f} (SE {s:.3f})")

    u, d, wr, age, y, w = simulate(rng, n, days, tau0=-0.30, tau_inf=0.10, lam=4.0)
    print("\nprimacy (change aversion): tau0 = -0.30 recovering to tau_inf = +0.10")
    for dd in (3, 7, 14, 28):
        est, se = user_level_lift(u, wr, y, d < dd, n)
        print(f"   cumulative after {dd:>2} days: {est:+.3f} (SE {se:.3f})")


if __name__ == "__main__":
    demo()
