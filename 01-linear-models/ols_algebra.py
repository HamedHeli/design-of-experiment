"""OLS algebra by hand: the estimator, its covariance matrix, standard errors, what duplicating rows does,
SD vs SE, why spread in a predictor shrinks its SE, and the usual assumption checks (VIF, Breusch-Pagan).

Companion code for ols-algebra-and-assumptions.md (same folder).

Key identities
    beta_hat        = (X^T X)^{-1} X^T y                       solve, never "divide" by a matrix
    Var_hat(beta)   = sigma_hat^2 (X^T X)^{-1}                 p x p
    SE(beta_j)      = sigma_hat sqrt([(X^T X)^{-1}]_jj)        square root of one diagonal entry
                    = sigma_hat / sqrt((n - 1) s_xj^2 (1 - R_j^2))     for a slope in a model with intercept
    duplicate rows  : beta unchanged, SE ratio = sqrt((n - p) / (2n - p))   (-> 1/sqrt(2) as n grows)

Run:  python 01-linear-models/ols_algebra.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def ols(X, y):
    """Least squares by solving the normal equations. Returns beta, covariance, SE, sigma^2 and RSS."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, p = X.shape
    xtx = X.T @ X
    beta = np.linalg.solve(xtx, X.T @ y)
    resid = y - X @ beta
    rss = float(resid @ resid)
    sigma2 = rss / (n - p)
    cov = sigma2 * np.linalg.inv(xtx)
    return {"beta": beta, "cov": cov, "se": np.sqrt(np.diag(cov)), "sigma2": sigma2, "rss": rss,
            "resid": resid}


def slopes_from_covariances(Z, y):
    """Slopes as Cov(Z)^{-1} Cov(Z, y) on centred data; intercept = ybar - zbar^T slopes.
    Z holds the predictors only (no column of ones)."""
    Z = np.asarray(Z, float)
    y = np.asarray(y, float)
    n = len(y)
    Zc = Z - Z.mean(0)
    yc = y - y.mean()
    cov_z = Zc.T @ Zc / (n - 1)
    cov_zy = Zc.T @ yc / (n - 1)
    slopes = np.linalg.solve(cov_z, cov_zy)
    return y.mean() - Z.mean(0) @ slopes, slopes


def se_from_spread(Z, sigma2, j):
    """SE of slope j written through the spread of predictor j and its R^2 on the other predictors:
    SE = sigma / sqrt((n - 1) s_j^2 (1 - R_j^2)), with VIF_j = 1 / (1 - R_j^2)."""
    Z = np.asarray(Z, float)
    n = Z.shape[0]
    s2 = Z[:, j].var(ddof=1)
    return float(np.sqrt(sigma2 / ((n - 1) * s2) * vif(Z)[j]))


def duplicate_rows(X, y):
    """Stack the data on top of itself: X^T X -> 2 X^T X and X^T y -> 2 X^T y."""
    return np.vstack([X, X]), np.concatenate([y, y])


def duplication_se_ratio(n, p):
    """Exact SE(duplicated) / SE(original): sigma~^2 = 2 RSS / (2n - p) against sigma^2 = RSS / (n - p),
    with (2 X^T X)^{-1} halving the inverse. Always below 1/sqrt(2) for finite n."""
    return float(np.sqrt((n - p) / (2 * n - p)))


def vif(Z):
    """Variance inflation factors: diagonal of the inverse correlation matrix of the predictors."""
    Z = np.asarray(Z, float)
    if Z.shape[1] == 1:
        return np.ones(1)
    return np.diag(np.linalg.inv(np.corrcoef(Z, rowvar=False)))


def breusch_pagan(X, resid):
    """Koenker's studentized Breusch-Pagan LM test: n R^2 from regressing e^2 on X (X includes intercept).
    Returns (LM, p-value) on p - 1 degrees of freedom."""
    X = np.asarray(X, float)
    e2 = np.asarray(resid, float) ** 2
    fit = ols(X, e2)
    tss = float(((e2 - e2.mean()) ** 2).sum())
    r2 = 1 - fit["rss"] / tss
    lm = len(e2) * r2
    df = X.shape[1] - 1
    return lm, float(stats.chi2.sf(lm, df))


def sd_vs_se(n=50, x_sd=1.0, sigma=1.0, reps=4000, n_boot=0, seed=0):
    """Draw many samples from one model and compare the true sampling SD of the slope with the
    average reported SE. Optionally a bootstrap SE from the first sample."""
    rng = np.random.default_rng(seed)
    slopes, ses = np.empty(reps), np.empty(reps)
    x = rng.normal(0, x_sd, n)                      # fixed design across replications
    X = np.column_stack([np.ones(n), x])
    for r in range(reps):
        y = 1 + 2 * x + rng.normal(0, sigma, n)
        fit = ols(X, y)
        slopes[r], ses[r] = fit["beta"][1], fit["se"][1]
    out = {"theory_sd": sigma / np.sqrt(((x - x.mean()) ** 2).sum()), "sd_of_slopes": slopes.std(ddof=1) if reps > 1 else float("nan"),
           "mean_se": ses.mean(), "sd_of_se": ses.std(ddof=1) if reps > 1 else float("nan")}
    if n_boot:
        y = 1 + 2 * x + rng.normal(0, sigma, n)
        idx = rng.integers(0, n, (n_boot, n))
        boot = np.array([ols(X[i], y[i])["beta"][1] for i in idx])
        out["bootstrap_se"] = boot.std(ddof=1)
        out["se_this_sample"] = ols(X, y)["se"][1]
    return out


def main():
    rng = np.random.default_rng(404)
    n = 30
    Z = np.column_stack([rng.normal(0, 1, n), rng.normal(0, 1, n)])
    X = np.column_stack([np.ones(n), Z])
    y = 1 + 2 * Z[:, 0] - Z[:, 1] + rng.normal(0, 1, n)
    fit = ols(X, y)
    b0, slopes = slopes_from_covariances(Z, y)
    print("beta (normal equations):  ", np.round(fit["beta"], 3))
    print("beta (Cov^-1 Cov):         ", np.round(np.r_[b0, slopes], 3))
    print("SE (diag of covariance):   ", np.round(fit["se"], 3))
    print("SE of slope 1 from spread: ", round(se_from_spread(Z, fit["sigma2"], 0), 3))

    Xd, yd = duplicate_rows(X, y)
    dup = ols(Xd, yd)
    print("\nDuplicate every row once")
    print("  beta unchanged:", np.allclose(dup["beta"], fit["beta"]))
    print(f"  SE ratio {dup['se'][1] / fit['se'][1]:.4f}  (exact {duplication_se_ratio(n, 3):.4f}, "
          f"large-n 0.7071)")

    print("\nSpread of x vs SE of the slope (n = 50, sigma = 1, 4000 samples)")
    print("  sd(x) | theory sigma/sqrt(Sxx) | SD of the 4000 slopes | mean SE | SD of the SE")
    for x_sd in (0.5, 1.0, 2.0):
        r = sd_vs_se(x_sd=x_sd)
        print(f"  {x_sd:5.1f} | {r['theory_sd']:.4f}                 | {r['sd_of_slopes']:.4f}"
              f"               | {r['mean_se']:.4f}  | {r['sd_of_se']:.4f}")
    r = sd_vs_se(reps=1, n_boot=2000)
    print(f"\nOne sample: SE {r['se_this_sample']:.4f}, bootstrap SE {r['bootstrap_se']:.4f}")

    print("\nCollinearity: corr(z1, z2) = 0.95")
    z1 = rng.normal(0, 1, 200)
    z2 = 0.95 * z1 + np.sqrt(1 - 0.95 ** 2) * rng.normal(0, 1, 200)
    print("  VIF:", np.round(vif(np.column_stack([z1, z2])), 2))

    xh = rng.uniform(0, 3, 200)
    Xh = np.column_stack([np.ones(200), xh])
    yh = 1 + xh + rng.normal(0, 0.3 + xh, 200)
    lm, pval = breusch_pagan(Xh, ols(Xh, yh)["resid"])
    print(f"\nBreusch-Pagan on errors with sd growing in x: LM = {lm:.1f}, p = {pval:.2g}")


if __name__ == "__main__":
    main()
