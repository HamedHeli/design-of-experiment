"""Table of tests: every row of the table run on one simulated dataset.

The README's table maps each normal-theory method (2-sample t, Welch, paired t, one-way ANOVA, randomized
block ANOVA, regression) to its multivariate-normal, binary, rank and "other" (permutation / bootstrap /
robust) counterparts. This file implements the ones that are short enough to write out, and calls SciPy for
the rest, so you can see the p-values and intervals side by side.

From scratch here: two-sample and paired Hotelling T^2, Hodges-Lehmann shift and its CI, McNemar,
Cochran's Q, two-sample and sign-flip permutation tests, a percentile bootstrap CI.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


# ---------------------------------------------------------------- multivariate normal
def hotelling_two_sample(x1, x2):
    """Two-sample Hotelling T^2 with pooled covariance.

    T^2 = n1 n2/(n1+n2) d' S_p^-1 d,  F = (n1+n2-p-1)/(p(n1+n2-2)) T^2 ~ F(p, n1+n2-p-1).
    """
    x1, x2 = np.atleast_2d(np.asarray(x1, float).T).T, np.atleast_2d(np.asarray(x2, float).T).T
    n1, p = x1.shape
    n2 = x2.shape[0]
    d = x1.mean(0) - x2.mean(0)
    sp = ((n1 - 1) * np.cov(x1, rowvar=False, ddof=1).reshape(p, p)
          + (n2 - 1) * np.cov(x2, rowvar=False, ddof=1).reshape(p, p)) / (n1 + n2 - 2)
    t2 = n1 * n2 / (n1 + n2) * d @ np.linalg.solve(sp, d)
    df2 = n1 + n2 - p - 1
    f = df2 / (p * (n1 + n2 - 2)) * t2
    return t2, f, stats.f.sf(f, p, df2)


def hotelling_paired(d):
    """One-sample Hotelling T^2 on difference vectors: T^2 = n dbar' S_d^-1 dbar,
    F = (n-p)/(p(n-1)) T^2 ~ F(p, n-p)."""
    d = np.atleast_2d(np.asarray(d, float).T).T
    n, p = d.shape
    dbar = d.mean(0)
    s = np.cov(d, rowvar=False, ddof=1).reshape(p, p)
    t2 = n * dbar @ np.linalg.solve(s, dbar)
    f = (n - p) / (p * (n - 1)) * t2
    return t2, f, stats.f.sf(f, p, n - p)


# ---------------------------------------------------------------- binary
def two_proportion_ci(y1, n1, y2, n2, alpha=0.05, method="agresti-caffo"):
    """CI for p1 - p2. 'wald' is the unpooled (unequal-variance) Wald interval; 'agresti-caffo' adds one
    success and one failure to each group first, which fixes Wald's poor coverage at small n."""
    if method == "agresti-caffo":
        y1, n1, y2, n2 = y1 + 1, n1 + 2, y2 + 1, n2 + 2
    p1, p2 = y1 / n1, y2 / n2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = stats.norm.ppf(1 - alpha / 2)
    return p1 - p2 - z * se, p1 - p2 + z * se


def mcnemar(b, c, exact=True):
    """McNemar test from the discordant counts b (yes->no) and c (no->yes).
    Exact: b ~ Bin(b+c, 1/2). Large-sample: (b-c)^2/(b+c) ~ chi^2_1."""
    if exact:
        return stats.binomtest(int(b), int(b + c), 0.5).pvalue
    return stats.chi2.sf((b - c) ** 2 / (b + c), 1)


def cochran_q(x):
    """Cochran's Q for a b x k binary table (b blocks, k treatments); ~ chi^2_{k-1}. k = 2 gives McNemar."""
    x = np.asarray(x, int)
    b, k = x.shape
    col, row, total = x.sum(0), x.sum(1), x.sum()
    q = (k - 1) * (k * np.sum(col ** 2) - total ** 2) / (k * total - np.sum(row ** 2))
    return q, stats.chi2.sf(q, k - 1)


# ---------------------------------------------------------------- rank
def hodges_lehmann_shift(x, y, alpha=0.05):
    """Hodges-Lehmann estimate of the shift y - x (median of all n1 n2 differences) and its CI from the
    order statistics of those differences, with the Mann-Whitney critical value (normal approximation)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    diffs = np.sort((y[None, :] - x[:, None]).ravel())
    n1, n2 = len(x), len(y)
    z = stats.norm.ppf(1 - alpha / 2)
    k = int(np.floor(n1 * n2 / 2 - z * np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)))
    k = max(k, 0)
    return np.median(diffs), (diffs[k], diffs[len(diffs) - k - 1])


def hodges_lehmann_paired(d, alpha=0.05):
    """One-sample Hodges-Lehmann: median of the Walsh averages (d_i + d_j)/2, i <= j, with a CI from their
    order statistics and the signed-rank critical value (normal approximation)."""
    d = np.asarray(d, float)
    n = len(d)
    i, j = np.triu_indices(n)
    w = np.sort((d[i] + d[j]) / 2)
    z = stats.norm.ppf(1 - alpha / 2)
    k = int(np.floor(n * (n + 1) / 4 - z * np.sqrt(n * (n + 1) * (2 * n + 1) / 24)))
    k = max(k, 0)
    return np.median(w), (w[k], w[len(w) - k - 1])


# ---------------------------------------------------------------- other: permutation / bootstrap
def permutation_test_two_sample(x, y, n_perm=10_000, rng=None):
    """Two-sided randomization test of ybar - xbar: shuffle the group labels."""
    rng = np.random.default_rng(rng)
    z = np.concatenate([x, y])
    obs = np.mean(y) - np.mean(x)
    n1 = len(x)
    stat = np.empty(n_perm)
    for b in range(n_perm):
        p = rng.permutation(z)
        stat[b] = p[n1:].mean() - p[:n1].mean()
    return (1 + np.sum(np.abs(stat) >= abs(obs) - 1e-12)) / (n_perm + 1)


def sign_flip_test(d, n_perm=10_000, rng=None):
    """Paired randomization test: under H0 each difference is equally likely to be +d_i or -d_i."""
    rng = np.random.default_rng(rng)
    d = np.asarray(d, float)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    stat = np.abs((signs * d).mean(1))
    return (1 + np.sum(stat >= obs - 1e-12)) / (n_perm + 1)


def bootstrap_ci_diff(x, y, n_boot=5_000, alpha=0.05, rng=None):
    """Percentile bootstrap CI for ybar - xbar, resampling within each group (so unequal variances are fine)."""
    rng = np.random.default_rng(rng)
    x, y = np.asarray(x, float), np.asarray(y, float)
    bx = rng.choice(x, size=(n_boot, len(x))).mean(1)
    by = rng.choice(y, size=(n_boot, len(y))).mean(1)
    return tuple(np.quantile(by - bx, [alpha / 2, 1 - alpha / 2]))


def block_permutation_test(y, n_perm=5_000, rng=None):
    """Randomized-block permutation test: permute treatment labels independently within each block
    (rows = blocks, columns = treatments) and recompute the RBD treatment F."""
    rng = np.random.default_rng(rng)
    y = np.asarray(y, float)

    def f_stat(m):
        b, k = m.shape
        resid = m - m.mean(1, keepdims=True) - m.mean(0, keepdims=True) + m.mean()
        ss_t = b * np.sum((m.mean(0) - m.mean()) ** 2)
        return (ss_t / (k - 1)) / (np.sum(resid ** 2) / ((k - 1) * (b - 1)))

    obs = f_stat(y)
    stat = np.array([f_stat(rng.permuted(y, axis=1)) for _ in range(n_perm)])
    return (1 + np.sum(stat >= obs - 1e-12)) / (n_perm + 1)


# ---------------------------------------------------------------- the table, run once
def run_table(seed=1):
    """Simulate skewed (lognormal) data with a real effect and run every row of the table.
    Returns {row: {column: result string}}."""
    rng = np.random.default_rng(seed)
    out = {}
    n = 25
    x = rng.lognormal(0.0, 1.0, n)
    y = rng.lognormal(0.5, 1.0, n)
    y_wide = rng.lognormal(0.5, 1.6, n)                                   # unequal spread
    x2 = np.column_stack([x, rng.lognormal(0.0, 1.0, n)])
    y2 = np.column_stack([y, rng.lognormal(0.3, 1.0, n)])
    bx, by = (x > 1).astype(int), (y > 1).astype(int)                    # dichotomized

    out["2-sample t"] = {
        "univariate normal": f"t-test p = {stats.ttest_ind(y, x).pvalue:.4f}",
        "multivariate normal": f"Hotelling T^2 (p=2) p = {hotelling_two_sample(y2, x2)[2]:.4f}",
        "proportion / binary": f"Fisher exact p = {stats.fisher_exact([[by.sum(), n - by.sum()], [bx.sum(), n - bx.sum()]]).pvalue:.4f}",
        "rank": f"Mann-Whitney p = {stats.mannwhitneyu(y, x).pvalue:.4f}",
        "other": f"permutation p = {permutation_test_two_sample(x, y, rng=rng):.4f}",
    }
    tci = stats.ttest_ind(y, x).confidence_interval()
    hl, hl_ci = hodges_lehmann_shift(x, y)
    out["2-sample t CI"] = {
        "univariate normal": f"[{tci.low:.2f}, {tci.high:.2f}]",
        "multivariate normal": "T^2 simultaneous / Bonferroni intervals",
        "proportion / binary": "p1-p2 in [{:.2f}, {:.2f}] (Agresti-Caffo)".format(
            *two_proportion_ci(by.sum(), n, bx.sum(), n)),
        "rank": f"HL shift {hl:.2f} in [{hl_ci[0]:.2f}, {hl_ci[1]:.2f}]",
        "other": "bootstrap [{:.2f}, {:.2f}]".format(*bootstrap_ci_diff(x, y, rng=rng)),
    }
    wci = stats.ttest_ind(y_wide, x, equal_var=False).confidence_interval()
    out["2-sample t CI unequal variance"] = {
        "univariate normal": f"Welch [{wci.low:.2f}, {wci.high:.2f}]",
        "multivariate normal": "Behrens-Fisher T^2 (Nel-van der Merwe)",
        "proportion / binary": "unpooled Wald / Newcombe",
        "rank": f"Brunner-Munzel p = {stats.brunnermunzel(y_wide, x).pvalue:.4f}",
        "other": "bootstrap [{:.2f}, {:.2f}]".format(*bootstrap_ci_diff(x, y_wide, rng=rng)),
    }

    before = rng.lognormal(0.0, 1.0, n)
    after = before * rng.lognormal(0.3, 0.5, n)
    d = after - before
    b = int(np.sum((before > 1) & (after <= 1)))
    c = int(np.sum((before <= 1) & (after > 1)))
    d2 = np.column_stack([d, rng.normal(0.2, 1, n)])
    out["paired t"] = {
        "univariate normal": f"paired t p = {stats.ttest_rel(after, before).pvalue:.4f}",
        "multivariate normal": f"paired Hotelling T^2 (p=2) p = {hotelling_paired(d2)[2]:.4f}",
        "proportion / binary": f"McNemar exact p = {mcnemar(b, c):.4f} (b={b}, c={c})",
        "rank": f"signed-rank p = {stats.wilcoxon(d).pvalue:.4f}",
        "other": f"sign test p = {stats.binomtest(int(np.sum(d > 0)), int(np.sum(d != 0))).pvalue:.4f}; "
                 f"sign-flip p = {sign_flip_test(d, rng=rng):.4f}",
    }
    pci = stats.ttest_rel(after, before).confidence_interval()
    hlp, hlp_ci = hodges_lehmann_paired(d)
    out["paired t CI"] = {
        "univariate normal": f"[{pci.low:.2f}, {pci.high:.2f}]",
        "multivariate normal": "T^2 simultaneous intervals on differences",
        "proportion / binary": f"(c-b)/n = {(c - b) / n:.2f} (Newcombe / Tango CI)",
        "rank": f"HL {hlp:.2f} in [{hlp_ci[0]:.2f}, {hlp_ci[1]:.2f}]",
        "other": "sign-test CI for median difference",
    }

    groups = [rng.lognormal(mu, 1.0, n) for mu in (0.0, 0.3, 0.6)]
    table = np.array([[np.sum(g > 1), np.sum(g <= 1)] for g in groups])
    out["1-way ANOVA"] = {
        "univariate normal": f"F p = {stats.f_oneway(*groups).pvalue:.4f}",
        "multivariate normal": "MANOVA (Pillai / Wilks)",
        "proportion / binary": f"chi^2 homogeneity p = {stats.chi2_contingency(table).pvalue:.4f}",
        "rank": f"Kruskal-Wallis p = {stats.kruskal(*groups).pvalue:.4f}",
        "other": "permutation F",
    }
    gh = stats.tukey_hsd(*groups, equal_var=False)
    out["k-sample CI unequal variance"] = {
        "univariate normal": f"Games-Howell, min p = {np.min(gh.pvalue[np.triu_indices(3, 1)]):.4f}",
        "multivariate normal": "Bonferroni James / Johansen T^2",
        "proportion / binary": "pairwise Newcombe + Bonferroni",
        "rank": "Dunn / Steel-Dwass / pairwise Brunner-Munzel",
        "other": "max-t bootstrap simultaneous CIs",
    }

    blocks = rng.normal(0, 2, (12, 1))
    yb = np.exp(0.3 * blocks + np.array([0.0, 0.3, 0.6]) + rng.normal(0, 0.8, (12, 3)))
    xb = (yb > np.median(yb)).astype(int)
    out["randomized block ANOVA"] = {
        "univariate normal": f"RBD F p = {rbd_f_pvalue(yb):.4f}",
        "multivariate normal": "two-way MANOVA without interaction",
        "proportion / binary": f"Cochran's Q p = {cochran_q(xb)[1]:.4f}",
        "rank": f"Friedman p = {stats.friedmanchisquare(*yb.T).pvalue:.4f}",
        "other": f"within-block permutation p = {block_permutation_test(yb, rng=rng):.4f}",
    }

    xr = rng.uniform(0, 10, 60)
    yr = 1 + 0.3 * xr + rng.standard_t(2, 60)                            # heavy-tailed errors
    ols = stats.linregress(xr, yr)
    ts = stats.theilslopes(yr, xr)
    out["regression"] = {
        "univariate normal": f"OLS slope {ols.slope:.2f}, p = {ols.pvalue:.2g}",
        "multivariate normal": "multivariate multiple regression",
        "proportion / binary": "logistic regression",
        "rank": f"Theil-Sen slope {ts.slope:.2f} in [{ts.low_slope:.2f}, {ts.high_slope:.2f}]",
        "other": "HC (sandwich) SEs, quantile / Huber regression, bootstrap",
    }
    return out


def rbd_f_pvalue(y):
    y = np.asarray(y, float)
    b, k = y.shape
    resid = y - y.mean(1, keepdims=True) - y.mean(0, keepdims=True) + y.mean()
    ms_t = b * np.sum((y.mean(0) - y.mean()) ** 2) / (k - 1)
    ms_e = np.sum(resid ** 2) / ((k - 1) * (b - 1))
    return stats.f.sf(ms_t / ms_e, k - 1, (k - 1) * (b - 1))


def demo():
    for row, cols in run_table().items():
        print(f"\n{row}")
        for col, res in cols.items():
            print(f"  {col:<22} {res}")


if __name__ == "__main__":
    demo()
