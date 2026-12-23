"""A 2x2 factorial geo experiment: billboards x digital ads, with a difference-in-differences readout.
Not in the STAT 404 notes (the design is ch. 5-6 of the notes, applied to geos).

The question
    The marketing team already runs a digital campaign and wants to know what billboards add. Two treatments
    at the same time: billboards (B) and digital ads (D). Randomize geos (cities / DMAs) to four cells:

        cell  billboards  digital   what it is
        A     yes         yes       both
        B     no          yes       digital only (today's business as usual)
        C     yes         no        billboards only
        D     no          no        neither (pure control)

    A - B           billboard lift *given that digital runs* (a simple effect, what the team asked for)
    C - D           billboard lift *without digital*
    (A - B) - (C - D)   the interaction: does each channel work better (synergy) or worse (overlap) with the other?
    Without cell C the interaction cannot be estimated; without D, neither can the billboard-alone effect.

Model used here (one row per geo; outcome = log weekly sales, pre and post period)
    log y_pre_g  = mu_g + e_pre_g
    log y_post_g = mu_g + trend + slope_g + tau_b x_b + tau_d x_d + tau_bd x_b x_d + e_post_g
    mu_g ~ N(0, 1)           geo size: huge differences between cities, persistent over time
    slope_g ~ N(0, 0.03)     geo-specific drift between the periods (what DiD cannot remove)
    e ~ N(0, 0.04)           week-to-week noise
    Effects are on the log scale, so 0.03 = about a 3% lift.

Analysis
    post only   regress log y_post on the cell indicators           (ignores the pre period)
    DiD         regress (log y_post - log y_pre) on them            (removes mu_g; difference in differences)
    ANCOVA      regress log y_post on them + log y_pre              (CUPED for geos, folder 12; never worse than DiD)
    One row per geo, so the geo is the unit and HC2 standard errors are cluster-robust (14.10).

Run:  python 14-online-ab-testing/12-factorial-geo-design/factorial_geo.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats

CELLS = ("A", "B", "C", "D")
# (billboards, digital) for each cell
CELL_X = {"A": (1, 1), "B": (0, 1), "C": (1, 0), "D": (0, 0)}

SCENARIOS = {
    "additive (no interaction)": dict(tau_b=0.03, tau_d=0.05, tau_bd=0.00),
    "synergy (better together)": dict(tau_b=0.02, tau_d=0.05, tau_bd=0.03),
    "overlap (billboards redundant with digital)": dict(tau_b=0.04, tau_d=0.05, tau_bd=-0.035),
}

# contrasts on the four cell means (A, B, C, D)
CONTRASTS = {
    "billboards | digital on  (A - B)": np.array([1, -1, 0, 0]),
    "billboards | digital off (C - D)": np.array([0, 0, 1, -1]),
    "digital | billboards off (B - D)": np.array([0, 1, 0, -1]),
    "billboards main effect (avg)": np.array([1, -1, 1, -1]) / 2,
    "digital main effect (avg)": np.array([1, 1, -1, -1]) / 2,
    "interaction (A - B) - (C - D)": np.array([1, -1, -1, 1]),
}


def truth(scenario):
    """True value of every contrast in a scenario (cell means on the log scale, relative to D)."""
    s = SCENARIOS[scenario]
    mean = {c: s["tau_b"] * xb + s["tau_d"] * xd + s["tau_bd"] * xb * xd for c, (xb, xd) in CELL_X.items()}
    m = np.array([mean[c] for c in CELLS])
    return {k: float(w @ m) for k, w in CONTRASTS.items()}


def assign_blocked(rng, size, cells=CELLS):
    """Blocked randomization: sort geos by pre-period size, cut into blocks of len(cells), shuffle within block.

    Returns an array of cell labels. Matching on size keeps big and small cities balanced across cells (03, 14.10).
    """
    g = len(size)
    k = len(cells)
    assert g % k == 0, "number of geos must be a multiple of the number of cells"
    order = np.argsort(size)
    lab = np.empty(g, dtype=object)
    for start in range(0, g, k):
        lab[order[start:start + k]] = rng.permutation(cells)
    return lab


def simulate(rng, n_geos=80, scenario="additive (no interaction)", cells=CELLS,
             sd_size=1.0, sd_slope=0.03, sd_noise=0.04, trend=0.01):
    """One geo experiment. Returns dict with cell labels, log pre and log post sales."""
    s = SCENARIOS[scenario]
    mu = rng.normal(0, sd_size, n_geos)
    pre = mu + rng.normal(0, sd_noise, n_geos)
    cell = assign_blocked(rng, pre, cells)
    xb = np.array([CELL_X[c][0] for c in cell])
    xd = np.array([CELL_X[c][1] for c in cell])
    post = (mu + trend + rng.normal(0, sd_slope, n_geos)
            + s["tau_b"] * xb + s["tau_d"] * xd + s["tau_bd"] * xb * xd + rng.normal(0, sd_noise, n_geos))
    return dict(cell=cell, pre=pre, post=post)


# ---- estimation ---------------------------------------------------------------------------------

def ols_hc2(X, y):
    """OLS coefficients with HC2 covariance (one row per geo = cluster-robust at the geo level, 14.10)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    r = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    meat = (X * (r ** 2 / (1 - h))[:, None]).T @ X
    return beta, xtx_inv @ meat @ xtx_inv


def cell_design(cell, cells=CELLS):
    """Cell-means coding: one indicator column per cell, no intercept, so coefficients are the cell means."""
    return np.column_stack([(cell == c).astype(float) for c in cells])


def estimate(data, method="did", cells=CELLS):
    """Cell means (on the chosen outcome) and their covariance.

    post: outcome = log post.  did: outcome = log post - log pre.
    ancova: log post on cell indicators + centred log pre (common slope); cell means at the average pre.
    """
    cell, pre, post = data["cell"], data["pre"], data["post"]
    X = cell_design(cell, cells)
    if method == "post":
        y = post
    elif method == "did":
        y = post - pre
    elif method == "ancova":
        y = post
        X = np.column_stack([X, pre - pre.mean()])
    else:
        raise ValueError(method)
    beta, cov = ols_hc2(X, y)
    k = len(cells)
    return beta[:k], cov[:k, :k]


def contrast(means, cov, w, df=None):
    """Estimate, SE and two-sided p-value of the contrast w @ means (t with df if given, else normal)."""
    est = float(w @ means)
    se = float(np.sqrt(w @ cov @ w))
    z = est / se
    p = 2 * (stats.t.sf(abs(z), df) if df else stats.norm.sf(abs(z)))
    return est, se, p


def analyse(data, method="did"):
    means, cov = estimate(data, method)
    df = len(data["cell"]) - 4 - (method == "ancova")
    return {k: contrast(means, cov, w, df) for k, w in CONTRASTS.items()}


# ---- design arithmetic ----------------------------------------------------------------------------

def contrast_se_factor(w, geos_per_cell):
    """SE of a contrast / sigma when each cell mean has variance sigma^2 / geos_per_cell: sqrt(sum w^2 / m)."""
    return float(np.sqrt(np.sum(np.asarray(w, float) ** 2) / geos_per_cell))


def geos_needed(effect, sigma, w, alpha=0.05, power=0.8):
    """Total geos (4 equal cells) for a two-sided z-test of contrast w to detect `effect` with given power."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    m = np.sum(np.asarray(w, float) ** 2) * (z * sigma / effect) ** 2
    return int(4 * np.ceil(m))


def three_cell_design(rng, n_geos=81, scenario="synergy (better together)"):
    """A, B, D only (no billboards-only cell). A - B is still estimable; C - D and the interaction are not."""
    data = simulate(rng, n_geos, scenario, cells=("A", "B", "D"))
    means, cov = estimate(data, "did", cells=("A", "B", "D"))
    return {"billboards | digital on  (A - B)": contrast(means, cov, np.array([1, -1, 0])),
            "digital | billboards off (B - D)": contrast(means, cov, np.array([0, 1, -1])),
            "A - D (both vs neither)": contrast(means, cov, np.array([1, 0, -1]))}


def main():
    rng = np.random.default_rng(2026)
    n = 80

    print("SE of each contrast in units of sigma / sqrt(geos per cell):")
    for k, w in CONTRASTS.items():
        print(f"  {k:36s} {contrast_se_factor(w, 1):.2f}")
    sigma = np.hypot(0.03, np.sqrt(2) * 0.04)
    print(f"\nGeos needed (80% power, alpha 0.05, sigma of the DiD outcome = {sigma:.3f}) to detect 3%:")
    for k in ("billboards | digital on  (A - B)", "billboards main effect (avg)", "interaction (A - B) - (C - D)"):
        print(f"  {k:36s} {geos_needed(0.03, sigma, CONTRASTS[k]):4d}")

    print(f"\nPost-only vs DiD vs ANCOVA, SE of A - B over the same data ({n} geos, 20 per cell):")
    d = simulate(rng, n)
    for meth in ("post", "did", "ancova"):
        e, se, _ = analyse(d, meth)["billboards | digital on  (A - B)"]
        print(f"  {meth:7s} estimate {e:+.3f}  se {se:.3f}")

    for scen in SCENARIOS:
        tr = truth(scen)
        # 400 replications: bias (mean estimate vs truth), typical SE, and power (share with p < 0.05)
        reps = np.array([[v for v in analyse(simulate(rng, n, scen)).values()] for _ in range(400)])
        print(f"\n{scen}  ({n} geos, DiD, 400 replications)")
        print(f"  {'contrast':36s} {'truth':>7s} {'mean est':>9s} {'mean se':>8s} {'p < 0.05':>9s}")
        for j, k in enumerate(CONTRASTS):
            print(f"  {k:36s} {tr[k] + 0:+7.3f} {reps[:, j, 0].mean():+9.3f} {reps[:, j, 1].mean():8.3f} "
                  f"{(reps[:, j, 2] < 0.05).mean():9.0%}")

    print("\nWithout the billboards-only cell (A, B, D; synergy scenario):")
    for k, (e, se, p) in three_cell_design(rng).items():
        print(f"  {k:36s} {e:+.3f} (se {se:.3f})")
    print("  billboards alone and the interaction: not estimable (A - B = tau_b + tau_bd; nothing separates them)")


if __name__ == "__main__":
    main()
