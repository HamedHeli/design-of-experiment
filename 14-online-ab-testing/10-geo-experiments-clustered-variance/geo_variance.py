"""Geo experiments: the variance of a treatment effect when whole geos are randomized. Not in the STAT 404 notes.

Toy model, order i in geo g
    Y_gi = alpha + beta T_g + u_gi,     T_g in {0, 1} assigned to whole geos (cities, DMAs, delivery zones)
    u_gi = geo-wide shock (weather, traffic, shopper supply) + order-level noise
    Var(u_gi) = sigma^2,  Corr(u_gi, u_gj) = rho for two orders in the same geo, 0 across geos.

Variance of one geo's mean of m orders
    IID formula:        sigma^2 / m
    true (clustered):   sigma^2 / m * [1 + (m - 1) rho]          design effect  DE = 1 + (m - 1) rho
    As m grows the true variance flattens at rho sigma^2: more orders per geo stop helping.
    Effective sample size n_eff = G m / DE, which tends to G / rho (not to G) as m -> infinity.

Sandwich (cluster-robust) variance of beta_hat
    (X'X)^{-1} [ sum_g X_g' u_g u_g' X_g ] (X'X)^{-1}
    keeps the within-geo cross-products u_gi u_gj that HC0 / White (diagonal only) throws away.

Sections
    1. design effect: simulated variance of a geo mean vs the IID and clustered formulas, as m grows
    2. false positives under the null for G = 10, 20, 50 geos: IID, HC1, CR1 (normal), CR2 (t_{G-1}),
       wild cluster bootstrap (Rademacher, null imposed) and randomization inference
    3. negative within-geo correlation (a zero-sum constraint): the clustered variance is SMALLER than IID
    4. the precision toolkit: matched pairs at assignment + ANCOVA/CUPED on the pre-period, with CR2 SEs

Every regressor here is constant within a geo, so all estimates and cluster-robust SEs are computed exactly from
geo-level sums (see geo_ols); tests/test_models.py checks this against the order-level robust_se.cluster_cov.

Run:  python 14-online-ab-testing/10-geo-experiments-clustered-variance/geo_variance.py     # ~5 s
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy import stats


# --------------------------------------------------------------------------------------------------------------
# simulation
def simulate_orders(rng, sizes, rho, sigma2=1.0, beta=0.0, t=None, alpha_g=None):
    """Order-level outcomes for geos of the given sizes. Returns y, geo label per order, T per geo."""
    G = len(sizes)
    geo = np.repeat(np.arange(G), sizes)
    if t is None:
        t = (rng.permutation(G) < G // 2).astype(float)
    base = np.zeros(G) if alpha_g is None else alpha_g
    shock = rng.normal(0, np.sqrt(rho * sigma2), G)
    y = base[geo] + beta * t[geo] + shock[geo] + rng.normal(0, np.sqrt((1 - rho) * sigma2), len(geo))
    return y, geo, t


def geo_sums(y, geo, G):
    """Per-geo order count, mean and within-geo sum of squares."""
    m = np.bincount(geo, minlength=G).astype(float)
    ybar = np.bincount(geo, y, G) / m
    wss = np.bincount(geo, (y - ybar[geo]) ** 2, G)
    return m, ybar, wss


# --------------------------------------------------------------------------------------------------------------
# estimation from geo-level sums
def geo_ols(Xg, m, ybar, wss=None, kinds=("IID", "HC1", "CR0", "CR1", "CR2")):
    """Order-level OLS of y on regressors that are constant within a geo, computed from geo sums.

    Xg: G x k geo-level design (row g is every order's x in geo g). Returns beta and a dict of covariance
    matrices. IID and HC1 need wss (the within-geo sum of squares), the CR ones do not.
    """
    G, k = Xg.shape
    n = m.sum()
    B = np.linalg.inv(Xg.T @ (Xg * m[:, None]))               # (X'X)^{-1}
    beta = B @ (Xg.T @ (m * ybar))
    ebar = ybar - Xg @ beta                                    # every order's residual = (y - ybar_g) + ebar_g
    V = {}
    if "IID" in kinds:
        V["IID"] = B * (wss.sum() + (m * ebar ** 2).sum()) / (n - k)
    if "HC1" in kinds:
        # meat = sum_i e_i^2 x_i x_i' = sum_g (wss_g + m_g ebar_g^2) x_g x_g'   (diagonal of Omega only)
        w = wss + m * ebar ** 2
        V["HC1"] = B @ (Xg.T * w) @ Xg @ B * n / (n - k)
    s = Xg * (m * ebar)[:, None]                               # X_g' e_g = m_g ebar_g x_g
    if "CR0" in kinds or "CR1" in kinds:
        V0 = B @ s.T @ s @ B
        V["CR0"] = V0
        V["CR1"] = V0 * G / (G - 1) * (n - 1) / (n - k)
    if "CR2" in kinds:
        # H_gg = c_g 11' with c_g = x_g' B x_g; (I - c 11')^{-1/2} scales the mean part by (1 - m c)^{-1/2}
        h = m * np.einsum("ij,jk,ik->i", Xg, B, Xg)
        s2 = s / np.sqrt(1 - h)[:, None]
        V["CR2"] = B @ s2.T @ s2 @ B
    return beta, V


def wild_cluster_bootstrap_p(Xg, m, ybar, j=1, B=399, rng=None):
    """Wild cluster bootstrap p-value for H0: beta_j = 0 (restricted residuals, Rademacher weights, CR1 t).

    Cameron, Gelbach & Miller (2008). Only geo means enter the CR1 t statistic, so the bootstrap is done on
    geo means: ybar*_g = fit_restricted_g + v_g * resid_restricted_g.
    """
    G, k = Xg.shape
    beta, V = geo_ols(Xg, m, ybar, kinds=("CR1",))
    t_obs = beta[j] / np.sqrt(V["CR1"][j, j])
    Xr = np.delete(Xg, j, axis=1)
    br = np.linalg.solve(Xr.T @ (Xr * m[:, None]), Xr.T @ (m * ybar))
    fit, res = Xr @ br, ybar - Xr @ br
    v = rng.choice([-1.0, 1.0], size=(B, G))
    Ys = fit + v * res                                          # B x G bootstrap geo means
    Bi = np.linalg.inv(Xg.T @ (Xg * m[:, None]))
    betas = Ys * m @ Xg @ Bi                                    # B x k (Bi symmetric)
    E = Ys - betas @ Xg.T                                       # B x G residual geo means
    a = Bi[j] @ Xg.T * m                                        # row j of B X' per geo: beta_j = sum_g a_g ybar_g
    var_j = (E ** 2 @ a ** 2) * G / (G - 1) * (m.sum() - 1) / (m.sum() - k)
    t_star = betas[:, j] / np.sqrt(var_j)
    return float((np.abs(t_star) >= abs(t_obs)).mean()), float(t_obs)


def randomization_p(t, m, ybar, perms):
    """Randomization-inference p-value for the order-weighted difference in means (sharp null of no effect).

    perms: P x G matrix of assignments the design could have produced (all of them when G is small)."""
    def diff(T):
        mt, mc = T * m, (1 - T) * m
        return (mt @ ybar) / mt.sum(-1) - (mc @ ybar) / mc.sum(-1)
    obs = diff(t)
    return float((np.abs(diff(perms)) >= abs(obs) - 1e-12).mean()), float(obs)


def all_assignments(G, n_treated):
    out = np.zeros((0, G))
    rows = [np.isin(np.arange(G), c).astype(float) for c in itertools.combinations(range(G), n_treated)]
    return np.array(rows) if rows else out


def design_effect(m, rho):
    return 1 + (m - 1) * rho


def effective_n(G, m, rho):
    return G * m / design_effect(m, rho)


# --------------------------------------------------------------------------------------------------------------
# 1. design effect
def section_design_effect(rng, rho=0.02, n_geos=2000):
    rows = []
    for m in (1, 10, 50, 200, 1000):
        y, geo, _ = simulate_orders(rng, np.full(n_geos, m), rho)
        ybar = np.bincount(geo, y) / m
        rows.append(dict(m=m, iid=1 / m, clustered=design_effect(m, rho) / m, simulated=ybar.var(ddof=1),
                         de=design_effect(m, rho), n_eff_per_geo=m / design_effect(m, rho)))
    return rows


# --------------------------------------------------------------------------------------------------------------
# 2. false positives under the null
def section_false_positives(rng, Gs=(10, 20, 50), mean_m=200, rho=0.02, reps=1000, alpha=0.05):
    out = {}
    for G in Gs:
        perms = all_assignments(G, G // 2) if G <= 12 else None
        rej = {k: 0 for k in ("IID", "HC1", "CR1 (z)", "CR2 (t_G-1)", "wild bootstrap", "randomization")}
        for _ in range(reps):
            sizes = rng.poisson(mean_m, G) + 20
            y, geo, t = simulate_orders(rng, sizes, rho)
            m, ybar, wss = geo_sums(y, geo, G)
            Xg = np.column_stack([np.ones(G), t])
            beta, V = geo_ols(Xg, m, ybar, wss)
            n = m.sum()
            z = lambda k: abs(beta[1]) / np.sqrt(V[k][1, 1])
            rej["IID"] += 2 * stats.t.sf(z("IID"), n - 2) < alpha
            rej["HC1"] += 2 * stats.t.sf(z("HC1"), n - 2) < alpha
            rej["CR1 (z)"] += 2 * stats.norm.sf(z("CR1")) < alpha
            rej["CR2 (t_G-1)"] += 2 * stats.t.sf(z("CR2"), G - 1) < alpha
            rej["wild bootstrap"] += wild_cluster_bootstrap_p(Xg, m, ybar, rng=rng)[0] < alpha
            P = perms if perms is not None else np.array([rng.permutation(t) for _ in range(499)])
            rej["randomization"] += randomization_p(t, m, ybar, P)[0] < alpha
        out[G] = {k: v / reps for k, v in rej.items()}
    return out


# --------------------------------------------------------------------------------------------------------------
# 3. negative within-geo correlation
def simulate_zero_sum(rng, G, m, gamma):
    """u_gi = eps_gi - gamma * mean_g(eps): a fixed per-geo total (capacity, budget) makes orders compete.

    Var(u) = 1 - (2 gamma - gamma^2)/m,  Cov = -(2 gamma - gamma^2)/m,  Var(geo mean) = (1 - gamma)^2 / m."""
    geo = np.repeat(np.arange(G), m)
    eps = rng.normal(size=G * m)
    u = eps - gamma * (np.bincount(geo, eps) / m)[geo]
    return u, geo


def zero_sum_rho(m, gamma):
    c = 2 * gamma - gamma ** 2
    return -c / (m - c)


def section_negative_rho(rng, G=20, m=10, gamma=0.8, reps=2000):
    est, se_iid, se_cr2 = [], [], []
    for _ in range(reps):
        u, geo = simulate_zero_sum(rng, G, m, gamma)
        t = (rng.permutation(G) < G // 2).astype(float)
        mm, ybar, wss = geo_sums(u, geo, G)
        beta, V = geo_ols(np.column_stack([np.ones(G), t]), mm, ybar, wss, kinds=("IID", "CR2"))
        est.append(beta[1])
        se_iid.append(np.sqrt(V["IID"][1, 1]))
        se_cr2.append(np.sqrt(V["CR2"][1, 1]))
    rho = zero_sum_rho(m, gamma)
    return dict(rho=rho, rho_min=-1 / (m - 1), de=design_effect(m, rho), true_sd=float(np.std(est)),
                se_iid=float(np.mean(se_iid)), se_cr2=float(np.mean(se_cr2)))


# --------------------------------------------------------------------------------------------------------------
# 4. matched pairs + ANCOVA / CUPED
def pair_assignment(rng, pre):
    """Sort geos by the pre-period metric, pair neighbours, flip a coin inside each pair."""
    order = np.argsort(pre)
    G = len(pre)
    t, pair = np.zeros(G), np.zeros(G, int)
    for p, (a, b) in enumerate(order.reshape(-1, 2)):
        first = rng.random() < 0.5
        t[a], t[b] = float(first), float(not first)
        pair[a] = pair[b] = p
    return t, pair


def section_precision(rng, G=20, mean_m=200, geo_sd=0.5, rho_shock=0.02, beta=0.05, reps=1000):
    """Geos differ a lot at baseline (geo_sd); the pre-period geo mean predicts it. Four analyses."""
    res = {k: dict(est=[], se=[], cover=0) for k in
           ("random, unadjusted", "random + ANCOVA", "matched pairs", "matched pairs + ANCOVA")}
    for _ in range(reps):
        sizes = rng.poisson(mean_m, G) + 20
        alpha_g = rng.normal(0, geo_sd, G)
        pre = alpha_g + rng.normal(0, np.sqrt(rho_shock + (1 - rho_shock) / sizes))   # pre-period geo mean
        for design in ("random", "matched pairs"):
            if design == "random":
                t, pair = (rng.permutation(G) < G // 2).astype(float), None
            else:
                t, pair = pair_assignment(rng, pre)
            y, geo, _ = simulate_orders(rng, sizes, rho_shock, beta=beta, t=t, alpha_g=alpha_g)
            m, ybar, wss = geo_sums(y, geo, G)
            for adj in (False, True):
                cols = [t]
                if pair is None:
                    cols.append(np.ones(G))
                else:
                    cols += [(pair == p).astype(float) for p in range(G // 2)]
                if adj:
                    cols.append(pre - pre.mean())
                Xg = np.column_stack(cols)
                b, V = geo_ols(Xg, m, ybar, kinds=("CR2",))
                se = np.sqrt(V["CR2"][0, 0])
                df = G - 1 if pair is None else G // 2 - 1
                q = stats.t.ppf(0.975, df)
                key = ("random" if pair is None else "matched pairs") + (" + ANCOVA" if adj else "")
                key = "random, unadjusted" if key == "random" else key
                r = res[key]
                r["est"].append(b[0])
                r["se"].append(se)
                r["cover"] += abs(b[0] - beta) <= q * se
    out = {}
    base = np.var(res["random, unadjusted"]["est"])
    for k, r in res.items():
        v = np.var(r["est"])
        out[k] = dict(mean=float(np.mean(r["est"])), sd=float(np.sqrt(v)), mean_se=float(np.mean(r["se"])),
                      coverage=r["cover"] / reps, var_ratio=float(v / base))
    return out


# --------------------------------------------------------------------------------------------------------------
def demo():
    rng = np.random.default_rng(1010)

    rho = 0.02
    print(f"1. Variance of one geo's mean of m orders, sigma^2 = 1, rho = {rho} (2000 simulated geos per row)")
    print("      m   IID 1/m   clustered DE/m   simulated   DE      orders worth per geo (m/DE)")
    for r in section_design_effect(rng, rho):
        print(f"  {r['m']:5d}   {r['iid']:.5f}   {r['clustered']:.5f}          {r['simulated']:.5f}"
              f"     {r['de']:5.2f}   {r['n_eff_per_geo']:6.1f}")
    print(f"  floor rho*sigma^2 = {rho}; each geo is worth at most 1/rho = {1 / rho:.0f} independent orders,"
          f" so n_eff -> G/rho, not G")

    print("\n2. False positive rate at alpha = 0.05, no true effect, ~200 orders per geo, rho = 0.02 (1000 tests each)")
    fp = section_false_positives(rng)
    keys = list(next(iter(fp.values())))
    print("   G   " + "  ".join(f"{k:>15s}" for k in keys))
    for G, r in fp.items():
        print(f"  {G:3d}  " + "  ".join(f"{r[k]:15.3f}" for k in keys))

    print("\n3. Negative within-geo correlation (fixed per-geo capacity), G = 20, m = 10, gamma = 0.8")
    nr = section_negative_rho(rng)
    print(f"  rho = {nr['rho']:.3f} (lowest possible -1/(m-1) = {nr['rho_min']:.3f}), design effect {nr['de']:.3f}")
    print(f"  true sd of beta_hat {nr['true_sd']:.4f}   mean IID SE {nr['se_iid']:.4f}   mean CR2 SE {nr['se_cr2']:.4f}")

    print("\n4. Precision toolkit, G = 20 geos, true beta = 0.05, geo baseline sd 0.5 (1000 tests each, CR2 SEs)")
    print("  design / analysis              mean est    sd     mean SE   95% CI coverage   variance vs random")
    for k, r in section_precision(rng).items():
        print(f"  {k:28s}   {r['mean']:+.4f}   {r['sd']:.4f}   {r['mean_se']:.4f}       {r['coverage']:.3f}"
              f"            {r['var_ratio']:.3f}")


if __name__ == "__main__":
    demo()
