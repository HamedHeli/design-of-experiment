"""Surrogate index: estimating a long-term treatment effect from short-term outcomes.
Athey, Chetty, Imbens & Kang (2019), "The Surrogate Index", NBER WP 26463. Not in the STAT 404 notes.

Setting
    W in {0, 1}   treatment (randomized in a short experiment, e.g. a new exploration algorithm in a feed)
    X             pre-treatment covariates (prior activity, tenure)
    S             a VECTOR of short-term outcomes observed after ~2 weeks (the surrogates):
                  D7 watch time, new-topic repeat visits, creator follows, quick-skip rate
    Y             the long-term outcome we care about but cannot wait for (D60 retention)

Two steps
    1. On historical (observational) data where Y IS observed, fit the surrogate index
           mu(s, x) = E[Y | S = s, X = x]
       Here: a logistic regression of Y on (1, X, S), fitted by IRLS in NumPy.
    2. In the short experiment, observe S_i, predict mu_hat(S_i, X_i) for every user, and take the
       difference in means
           tau_hat = mean(mu_hat | W = 1) - mean(mu_hat | W = 0).

Assumptions (Athey et al.)
    Surrogacy:      W independent of Y given (S, X) in the experiment. Every path W -> Y goes through S.
    Comparability:  the distribution of Y given (S, X) is the same in the historical and the experimental
                    population, so mu learned on old data applies to the new one.
    Under both, E[mu(S, X) | W = w] = E[Y | W = w], so tau_hat is unbiased for the long-term effect.

What the simulation shows
    A  both assumptions hold: tau_hat recovers the true D60 effect, with a smaller SE than waiting for Y.
    -  a single surrogate (D7 watch time) gets the SIGN wrong; adding surrogates removes the bias.
    B  novelty effect: the new algorithm inflates 2-week watch time and new-topic visits without the
       retention that normally comes with them (a W -> Y path that bypasses S): surrogacy fails.
    C  drift: new-topic repeats predict retention less than they did in the historical period:
       comparability fails.
    Holdout: ramp to 95% on the index, keep a 5% long-term holdout, and after 60 days test whether
       realized - predicted differs from 0. A passes; B and C are flagged.

Run:  python 14-online-ab-testing/05-metric-alignment-surrogate-index/surrogate_index.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats

SURROGATES = ["D7 watch time", "new-topic repeats", "creator follows", "quick-skip rate"]

# --- the data-generating model ----------------------------------------------------------------------
# surrogates: S = X A + lam * e + tau * W + noise,   e = unobserved engagement (drives S only, not Y directly)
A = np.array([[0.8, 0.3, 0.2, -0.4],      # prior activity
              [0.2, 0.0, 0.3, 0.0]])      # tenure
LAM = np.array([0.9, 0.6, 0.5, -0.5])
NOISE_SD = np.array([0.6, 0.8, 0.8, 0.7])
# D60 retention: logit P(Y = 1) = B0 + X BX + S BS     (Y depends on S, X and independent noise only)
B0, BX = -0.6, np.array([0.3, 0.4])
BS = np.array([0.25, 0.6, 0.5, -0.5])

SCENARIOS = {
    # tau: effect of the exploration algorithm on each surrogate. It costs a little watch time and adds
    # quick skips (users see unfamiliar content), but builds new-topic habits and follows.
    "A: assumptions hold": dict(tau=[-0.10, 0.30, 0.20, 0.15], novelty=[0, 0, 0, 0], bs_now=BS),
    # novelty: an extra 2-week bump in observed S that does not carry the usual retention with it
    "B: novelty effect (surrogacy fails)": dict(tau=[-0.10, 0.30, 0.20, 0.15], novelty=[0.30, 0.30, 0, 0],
                                                bs_now=BS),
    # the S -> Y relation drifted since the historical period: new-topic repeats matter half as much
    "C: drift in Y|S (comparability fails)": dict(tau=[-0.10, 0.30, 0.20, 0.15], novelty=[0, 0, 0, 0],
                                                  bs_now=BS * np.array([1, 0.5, 1, 1])),
}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def draw_units(rng, n):
    """Everything about a user that does not depend on the treatment (shared by both potential outcomes)."""
    return {"X": rng.standard_normal((n, 2)), "e": rng.standard_normal(n),
            "eps": rng.standard_normal((n, 4)) * NOISE_SD, "u": rng.random(n)}


def outcomes(units, w, scen=None, historical=False):
    """Observed surrogates S, P(Y = 1) and Y for treatment vector (or scalar) w."""
    scen = scen or SCENARIOS["A: assumptions hold"]
    w = np.broadcast_to(np.asarray(w, float), units["e"].shape)[:, None]
    X = units["X"]
    s_true = X @ A + units["e"][:, None] * LAM + units["eps"] + w * np.asarray(scen["tau"])
    s_obs = s_true + w * np.asarray(scen["novelty"])          # novelty shows in S but not in Y
    bs = BS if historical else np.asarray(scen["bs_now"])
    p = sigmoid(B0 + X @ BX + s_true @ bs)
    return s_obs, p, (units["u"] < p).astype(float)


def true_effect(scen, rng, n=1_000_000):
    """Long-term ATE from potential outcomes on the same units: mean P(Y=1 | W=1) - P(Y=1 | W=0)."""
    u = draw_units(rng, n)
    return outcomes(u, 1, scen)[1].mean() - outcomes(u, 0, scen)[1].mean()


# --- step 1: the surrogate index ---------------------------------------------------------------------
def fit_logistic(Z, y, iters=50, tol=1e-10):
    """Logistic regression by iteratively reweighted least squares (Newton-Raphson)."""
    beta = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = sigmoid(Z @ beta)
        H = Z.T @ (Z * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, Z.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    return beta


class SurrogateIndex:
    """mu_hat(s, x) = P_hat(Y = 1 | S = s, X = x) from historical data, using the surrogate columns `cols`."""

    def __init__(self, cols=(0, 1, 2, 3)):
        self.cols = list(cols)

    def design(self, X, S):
        return np.column_stack([np.ones(len(X)), X, S[:, self.cols]])

    def fit(self, X, S, Y):
        self.beta = fit_logistic(self.design(X, S), Y)
        return self

    def predict(self, X, S):
        return sigmoid(self.design(X, S) @ self.beta)


# --- step 2: the effect estimate ---------------------------------------------------------------------
def diff_in_means(v, w):
    """Difference in means of v between W = 1 and W = 0 with its Welch (unpooled) SE."""
    a, b = v[w == 1], v[w == 0]
    return a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


def surrogate_effect(index, X, S, w):
    """tau_hat_surrogate and its SE (the SE treats mu_hat as fixed: fine when the historical sample is large)."""
    return diff_in_means(index.predict(X, S), w)


# --- validation: the long-term holdout ---------------------------------------------------------------
def holdout_check(index, X, S, Y, w):
    """After the long-term outcome arrives for a ramped population (W = 1) and its holdout (W = 0):
    realized effect, index-predicted effect on the same users, and a test of the gap.
    gap = mean(Y - mu_hat | W = 1) - mean(Y - mu_hat | W = 0): zero in expectation under surrogacy and
    comparability (any shift in the level of Y common to both arms cancels)."""
    mu = index.predict(X, S)
    realized, se_r = diff_in_means(Y, w)
    predicted, se_p = diff_in_means(mu, w)
    gap, se_g = diff_in_means(Y - mu, w)
    return {"realized": realized, "se_realized": se_r, "predicted": predicted, "se_predicted": se_p,
            "gap": gap, "se_gap": se_g, "p_gap": 2 * stats.norm.sf(abs(gap / se_g))}


# --- demos -----------------------------------------------------------------------------------------
def historical_data(rng, n=200_000):
    u = draw_units(rng, n)
    S, _, Y = outcomes(u, 0, historical=True)
    return u["X"], S, Y


def experiment(rng, scen, n=100_000, share_treated=0.5):
    u = draw_units(rng, n)
    w = (rng.random(n) < share_treated).astype(float)
    S, _, Y = outcomes(u, w, scen)
    return u["X"], S, Y, w


def demo():
    rng = np.random.default_rng(14)
    Xh, Sh, Yh = historical_data(rng)
    full = SurrogateIndex().fit(Xh, Sh, Yh)
    print(f"step 1: index fitted on {len(Yh):,} historical users (D60 retention {Yh.mean():.3f})")
    print("  logistic coefficients (intercept, activity, tenure, " + ", ".join(SURROGATES) + "):")
    print("  " + "  ".join(f"{b:+.3f}" for b in full.beta))

    truth = {k: true_effect(sc, rng) for k, sc in SCENARIOS.items()}

    print("\nstep 2: 2-week experiment, 100,000 users, 50/50 (estimates in percentage points of D60 retention)")
    print(f"{'scenario':<40}{'true':>7}{'index':>8}{'SE':>6}{'bias':>7}   {'wait 60 days: Y diff':>20}{'SE':>6}")
    for k, sc in SCENARIOS.items():
        X, S, Y, w = experiment(rng, sc)
        est, se = surrogate_effect(full, X, S, w)
        ey, sey = diff_in_means(Y, w)
        print(f"{k:<40}{100 * truth[k]:>7.2f}{100 * est:>8.2f}{100 * se:>6.2f}{100 * (est - truth[k]):>+7.2f}"
              f"   {100 * ey:>20.2f}{100 * sey:>6.2f}")

    scA = SCENARIOS["A: assumptions hold"]
    X, S, Y, w = experiment(rng, scA)
    print(f"\nwhy a vector: scenario A, adding surrogates one at a time (true effect {100 * truth['A: assumptions hold']:.2f} pp)")
    d = [diff_in_means(S[:, j], w)[0] for j in range(4)]
    print("  effect on each surrogate: " + ", ".join(f"{SURROGATES[j]} {d[j]:+.3f}" for j in range(4)))
    for cols in ([0], [0, 3], [0, 3, 2], [0, 3, 2, 1]):
        idx = SurrogateIndex(cols).fit(Xh, Sh, Yh)
        est, se = surrogate_effect(idx, X, S, w)
        names = " + ".join(SURROGATES[j] for j in cols)
        print(f"  {names:<70}{100 * est:>+7.2f} ({100 * se:.2f})")

    reps, n = 300, 20_000
    est, se = np.empty(reps), np.empty(reps)
    for r in range(reps):
        X, S, Y, w = experiment(rng, scA, n=n)
        est[r], se[r] = surrogate_effect(full, X, S, w)
    t = truth["A: assumptions hold"]
    cover = (np.abs(est - t) < 1.96 * se).mean()
    print(f"\nscenario A, {reps} experiments of {n:,} users: mean estimate {100 * est.mean():.2f} (true {100 * t:.2f}), "
          f"sd {100 * est.std():.3f}, mean SE {100 * se.mean():.3f}, 95% CI coverage {cover:.2f}")

    print("\nholdout playbook: ramp to 95% on the index, 5% long-term holdout (200,000 users), D60 read after 60 days")
    print(f"{'scenario':<40}{'predicted':>10}{'realized':>10}{'(SE)':>7}{'gap':>8}{'(SE)':>7}{'p':>8}   verdict")
    for k, sc in SCENARIOS.items():
        X, S, Y, w = experiment(rng, sc, n=200_000, share_treated=0.95)
        h = holdout_check(full, X, S, Y, w)
        verdict = "index confirmed" if h["p_gap"] > 0.05 else "index FAILED: recalibrate"
        print(f"{k:<40}{100 * h['predicted']:>10.2f}{100 * h['realized']:>10.2f}{100 * h['se_realized']:>7.2f}"
              f"{100 * h['gap']:>+8.2f}{100 * h['se_gap']:>7.2f}{h['p_gap']:>8.4f}   {verdict}")


if __name__ == "__main__":
    demo()
