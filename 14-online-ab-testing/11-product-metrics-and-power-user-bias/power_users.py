"""Product metrics and power-user bias: how a few heavy users can hijack a volume metric. Not in the STAT 404 notes.

The problem
    A music app tests a new recommendation algorithm. The obvious metric is total listening minutes (or total
    streams) per user. But listening is extremely skewed: a daily 3-hour listener produces as many minutes in
    one week as 126 casual users who listen 10 minutes once a week. A mean of minutes is, in effect, a vote
    weighted by minutes, so the algorithm that wins is the one that pleases the heaviest users, even if it
    fails the much larger casual majority.

Model used here (one row per user, one week = 7 days)
    tier         ~ Categorical(casual 60%, core 30%, power 10%)
    active day   ~ Bernoulli(p_active[tier]) per day                 casual ~1x/week, core ~4x, power daily
    minutes      ~ LogNormal(log median[tier], 0.6) on an active day casual 10, core 30, power 180 min/day
    success      ~ Bernoulli(q_success[tier]) per active day         a "successful session": a recommended
                                                                     track played > 30 s without a skip
    Treatment changes p_active, the median minutes and q_success by tier (the three SCENARIOS below).

Metrics compared (user = randomization unit; every one is analysed with the right SE)
    minutes per user           mean of weekly minutes                   volume: dominated by power users
    successful sessions share  sum(successes) / sum(sessions)           session-weighted ratio (delta method)
    per-user success rate      mean over users of successes / sessions  user-weighted ("mean of means")
    users with >= 1 success    mean of 1{successes >= 1}                user-weighted reach
    log minutes                mean of log(1 + weekly minutes)          dampens volume
    capped minutes             mean of sum_day min(minutes_day, 30)     caps daily credit at 30 min

Run:  python 14-online-ab-testing/11-product-metrics-and-power-user-bias/power_users.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats

TIERS = ("casual", "core", "power")
SHARES = np.array([0.60, 0.30, 0.10])
DAYS = 7
CAP_MIN_PER_DAY = 30.0

CONTROL = dict(p_active=(1 / 7, 4 / 7, 0.95), median=(10.0, 30.0, 180.0), q_success=(0.55, 0.60, 0.60))

# multipliers on control by tier (casual, core, power); q_shift is added to the success probability
SCENARIOS = {
    "A: tuned for heavy listeners": dict(active=(0.85, 1.0, 1.0), minutes=(0.9, 1.0, 1.08),
                                         q_shift=(-0.10, 0.0, 0.03)),
    "B: autoplay keeps playing": dict(active=(1.0, 1.0, 1.0), minutes=(1.0, 1.0, 1.25), q_shift=(0.0, 0.0, 0.0)),
    "C: better for everyone": dict(active=(1.05, 1.02, 1.0), minutes=(1.03, 1.03, 1.03),
                                   q_shift=(0.04, 0.03, 0.02)),
}


def arm_params(scenario=None):
    """Per-tier parameters (arrays of length 3) for control (None) or a treatment scenario."""
    p = np.array(CONTROL["p_active"])
    med = np.array(CONTROL["median"])
    q = np.array(CONTROL["q_success"])
    if scenario is not None:
        s = SCENARIOS[scenario]
        p = np.clip(p * np.array(s["active"]), 0, 1)
        med = med * np.array(s["minutes"])
        q = np.clip(q + np.array(s["q_shift"]), 0, 1)
    return p, med, q


def simulate(rng, n, scenario=None, sigma=0.6):
    """One arm of n users. Returns dict of per-user arrays: tier, sessions, successes, minutes, capped."""
    p, med, q = arm_params(scenario)
    tier = rng.choice(3, size=n, p=SHARES)
    active = rng.random((n, DAYS)) < p[tier][:, None]
    day_min = np.where(active, med[tier][:, None] * np.exp(sigma * rng.standard_normal((n, DAYS))), 0.0)
    success = active & (rng.random((n, DAYS)) < q[tier][:, None])
    return dict(tier=tier, sessions=active.sum(1).astype(float), successes=success.sum(1).astype(float),
                minutes=day_min.sum(1), capped=np.minimum(day_min, CAP_MIN_PER_DAY).sum(1))


# ---- per-user and ratio estimators -----------------------------------------------------------------

def mean_and_se(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def ratio_and_se(num, den):
    """Ratio of per-user sums, sum(num) / sum(den), with the delta-method SE (user = unit, see 14.01)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)
    mn, md = num.mean(), den.mean()
    r = mn / md
    var = (num.var(ddof=1) - 2 * r * np.cov(num, den)[0, 1] + r ** 2 * den.var(ddof=1)) / (md ** 2 * n)
    return r, np.sqrt(var)


def per_user_rate(num, den):
    """Mean of per-user ratios over users with den > 0 ("mean of means": one user, one vote)."""
    keep = den > 0
    return num[keep] / den[keep]


METRICS = {
    # name: (function(arm) -> (estimate, se), weighting)
    "minutes per user": (lambda a: mean_and_se(a["minutes"]), "by volume"),
    "successful-session share": (lambda a: ratio_and_se(a["successes"], a["sessions"]), "by sessions"),
    "per-user success rate": (lambda a: mean_and_se(per_user_rate(a["successes"], a["sessions"])), "one user, one vote"),
    "users with >= 1 success": (lambda a: mean_and_se(a["successes"] >= 1), "one user, one vote"),
    "log(1 + minutes)": (lambda a: mean_and_se(np.log1p(a["minutes"])), "dampened"),
    "capped minutes (30/day)": (lambda a: mean_and_se(a["capped"]), "dampened"),
}


def compare(est_c, se_c, est_t, se_t):
    """Relative lift (T - C) / C with a delta-method SE, and a two-sided z p-value."""
    diff = est_t - est_c
    se_diff = np.hypot(se_c, se_t)
    lift = diff / est_c
    se_lift = np.sqrt(se_t ** 2 / est_c ** 2 + est_t ** 2 * se_c ** 2 / est_c ** 4)
    p = 2 * stats.norm.sf(abs(diff / se_diff))
    return lift, se_lift, p


def analyse(ctrl, trt, metrics=METRICS):
    out = {}
    for name, (f, _) in metrics.items():
        ec, sc = f(ctrl)
        et, st = f(trt)
        out[name] = compare(ec, sc, et, st)
    return out


def by_tier(ctrl, trt, metric="per-user success rate"):
    """The metric's lift within each activity tier (stratified readout)."""
    f = METRICS[metric][0]
    res = {}
    for k, name in enumerate(TIERS):
        c = {key: v[ctrl["tier"] == k] for key, v in ctrl.items()}
        t = {key: v[trt["tier"] == k] for key, v in trt.items()}
        res[name] = compare(*f(c), *f(t))
    return res


def casual_guardrail(ctrl, trt, margin=0.01, alpha=0.05, metric="per-user success rate"):
    """Non-inferiority on the casual tier: pass if the lower one-sided CI bound of the lift is > -margin."""
    lift, se, _ = by_tier(ctrl, trt, metric)["casual"]
    lower = lift - stats.norm.ppf(1 - alpha) * se
    return lower > -margin, lower


# ---- how much weight each tier gets -----------------------------------------------------------------

def implied_weights(arm):
    """Share of users vs share of minutes, sessions, log minutes and capped minutes held by each tier."""
    rows = {}
    for k, name in enumerate(TIERS):
        m = arm["tier"] == k
        rows[name] = dict(users=m.mean(),
                          minutes=arm["minutes"][m].sum() / arm["minutes"].sum(),
                          sessions=arm["sessions"][m].sum() / arm["sessions"].sum(),
                          log_minutes=np.log1p(arm["minutes"][m]).sum() / np.log1p(arm["minutes"]).sum(),
                          capped=arm["capped"][m].sum() / arm["capped"].sum())
    return rows


def top_share(x, frac):
    """Share of the total held by the top `frac` of users (concentration)."""
    x = np.sort(np.asarray(x, float))[::-1]
    return x[: max(1, int(round(frac * len(x))))].sum() / x.sum()


def weekly_equivalents(power_min_per_day=180.0, casual_min_per_week=10.0, days=7):
    """How many casual users one power user outweighs in a minutes-weighted metric over one week."""
    return power_min_per_day * days / casual_min_per_week


def main():
    rng = np.random.default_rng(2026)
    n = 100_000
    ctrl = simulate(rng, n)

    print(f"One 180-min/day listener = {weekly_equivalents():.0f} casual 10-min/week listeners in weekly minutes\n")

    print("Who the metric listens to (control arm, share of total):")
    w = implied_weights(ctrl)
    print(f"{'tier':8s} {'users':>7s} {'minutes':>8s} {'sessions':>9s} {'log min':>8s} {'capped':>7s}")
    for name, r in w.items():
        print(f"{name:8s} {r['users']:7.1%} {r['minutes']:8.1%} {r['sessions']:9.1%} "
              f"{r['log_minutes']:8.1%} {r['capped']:7.1%}")
    print(f"top 1% of users hold {top_share(ctrl['minutes'], 0.01):.1%} of minutes, "
          f"top 10% hold {top_share(ctrl['minutes'], 0.10):.1%}\n")

    for scen in SCENARIOS:
        trt = simulate(rng, n, scen)
        res = analyse(ctrl, trt)
        print(scen)
        for name, (lift, se, p) in res.items():
            print(f"  {name:28s} {lift:+7.1%}  (se {se:.1%}, p = {p:.2g})  [{METRICS[name][1]}]")
        tiers = by_tier(ctrl, trt)
        print("  per-user success rate by tier: "
              + ", ".join(f"{k} {v[0]:+.1%}" for k, v in tiers.items()))
        ok, lower = casual_guardrail(ctrl, trt)
        print(f"  casual-tier guardrail (lower 95% bound > -1%): {'pass' if ok else 'FAIL'} ({lower:+.1%})\n")


if __name__ == "__main__":
    main()
