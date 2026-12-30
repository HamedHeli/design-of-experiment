"""Fast correctness checks for every implementation in the repo.

Each check compares against statsmodels / scipy, a closed form, brute-force enumeration or a
defining property. Run from the repo root:  python -m pytest -q
"""

from __future__ import annotations

import importlib.util
import itertools
import os
import sys

import numpy as np
import pytest
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(folder, name):
    path = os.path.join(ROOT, folder, name + ".py")
    sys.path.insert(0, os.path.join(ROOT, folder))
    spec = importlib.util.spec_from_file_location(f"{folder.replace('-', '_')}_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# 00 ---------------------------------------------------------------------------------
def test_randomization_removes_observational_bias():
    m = load("00-introduction-and-principles", "observational_vs_randomized")
    rng = np.random.default_rng(0)
    obs = np.mean([m.estimate(*m.simulate(rng, 40, "observational"), "observational") for _ in range(300)])
    rnd = np.mean([m.estimate(*m.simulate(rng, 40, "randomized"), "randomized") for _ in range(300)])
    assert obs > 3 and abs(rnd - 1) < 0.2


# 01 ---------------------------------------------------------------------------------
def test_ols_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    m = load("01-linear-models", "linear_model")
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(30), rng.normal(size=(30, 3))])
    y = X @ [1, 2, 0, -1] + rng.normal(size=30)
    fit, ref = m.fit_ols(X, y), sm.OLS(y, X).fit()
    assert np.allclose(fit.beta, ref.params) and np.allclose(fit.se, ref.bse) and np.allclose(fit.p, ref.pvalues)
    assert np.isclose(m.anova_table(X, y)["Regression"]["F"], ref.fvalue)
    F, p, _ = m.extra_ss_test(X, X[:, :2], y)
    Fr = ref.f_test(np.eye(4)[2:])
    assert np.isclose(F, float(np.squeeze(Fr.fvalue))) and np.isclose(p, float(Fr.pvalue))


def test_prediction_intervals_match_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    m = load("01-linear-models", "linear_model")
    rng = np.random.default_rng(2)
    X = np.column_stack([np.ones(25), rng.normal(size=25)])
    y = 1 + X[:, 1] + rng.normal(size=25)
    x0 = np.array([1.0, 0.7])
    _, ci, pi = m.predict(m.fit_ols(X, y), x0)
    f = sm.OLS(y, X).fit().get_prediction(x0[None]).summary_frame(alpha=0.05)
    assert np.allclose(ci, f[["mean_ci_lower", "mean_ci_upper"]].values[0])
    assert np.allclose(pi, f[["obs_ci_lower", "obs_ci_upper"]].values[0])


def test_boxcox_finds_log_for_lognormal():
    m = load("01-linear-models", "linear_model")
    rng = np.random.default_rng(3)
    g = np.repeat(np.arange(4), 30)
    X = np.eye(4)[g]
    y = np.exp(1 + 0.5 * g + 0.3 * rng.normal(size=len(g)))
    _, best, (lo, hi) = m.boxcox_profile(X, y, np.linspace(-1, 1.5, 101))
    assert lo <= 0 <= hi and abs(best) < 0.4


# 02 ---------------------------------------------------------------------------------
def test_one_way_anova_matches_scipy_and_codings_agree():
    m = load("02-completely-randomized-designs", "crd")
    rng = np.random.default_rng(4)
    g = np.repeat(np.arange(4), [5, 6, 7, 5])
    y = g * 0.5 + rng.normal(size=len(g))
    an = m.one_way_anova(y, g)
    ref = stats.f_oneway(*[y[g == k] for k in range(4)])
    assert np.isclose(an["F"], ref.statistic) and np.isclose(an["p"], ref.pvalue)
    fits = [X @ np.linalg.lstsq(X, y, rcond=None)[0] for X in m.design_matrices(g)]
    assert np.allclose(fits[0], fits[1]) and np.allclose(fits[0], fits[2])


def test_orthogonal_polynomial_contrasts_split_ss_treatments():
    m = load("02-completely-randomized-designs", "crd")
    C = m.orthogonal_poly_contrasts([1, 2, 3, 4, 5])
    assert np.allclose(C.sum(0), 0) and np.allclose(C.T @ C, np.eye(4))
    assert np.allclose(C[:, 0] / C[-1, 0], np.array([-2, -1, 0, 1, 2]) / 2)   # linear is linear
    rng = np.random.default_rng(5)
    g = np.repeat(np.arange(5), 4)
    y = rng.normal(size=20) + (g - 2) ** 2
    an = m.one_way_anova(y, g)
    assert np.isclose(sum(m.contrast(an, c)["ss"] for c in C.T), an["ss_trt"])


# 03 ---------------------------------------------------------------------------------
def test_rbd_anova_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.formula.api")
    from statsmodels.stats.anova import anova_lm
    import pandas as pd
    m = load("03-randomized-blocks-and-two-way", "rbd")
    rng = np.random.default_rng(6)
    Y = rng.normal(size=(4, 5)) + np.arange(5)[None]
    an = m.rbd_anova(Y)
    df = pd.DataFrame([(i, j, Y[i, j]) for i in range(4) for j in range(5)], columns=["t", "b", "y"])
    ref = anova_lm(sm.ols("y ~ C(t) + C(b)", df).fit())
    assert np.isclose(an["F_t"], ref.loc["C(t)", "F"]) and np.isclose(an["ss_r"], ref.loc["Residual", "sum_sq"])


def test_two_way_and_tukey():
    sm = pytest.importorskip("statsmodels.formula.api")
    from statsmodels.stats.anova import anova_lm
    import pandas as pd
    m = load("03-randomized-blocks-and-two-way", "rbd")
    rng = np.random.default_rng(7)
    Y = rng.normal(size=(3, 4, 2))
    out = m.two_way_anova(Y)
    df = pd.DataFrame([(i, j, Y[i, j, k]) for i in range(3) for j in range(4) for k in range(2)],
                      columns=["a", "b", "y"])
    ref = anova_lm(sm.ols("y ~ C(a) * C(b)", df).fit())
    assert np.isclose(out["AB"]["F"], ref.loc["C(a):C(b)", "F"])
    # Tukey's test flags a multiplicative table and not its log
    a, c = np.linspace(1, 3, 5), np.linspace(1, 4, 6)
    Ym = np.outer(a, c) * np.exp(0.01 * rng.normal(size=(5, 6)))
    assert m.tukey_nonadditivity(Ym)[2] < 1e-4 and m.tukey_nonadditivity(np.log(Ym))[2] > 0.01


# 04 ---------------------------------------------------------------------------------
def test_factorial_anova_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.formula.api")
    from statsmodels.stats.anova import anova_lm
    import pandas as pd
    m = load("04-factorial-experiments", "factorial")
    rng = np.random.default_rng(8)
    Y = rng.normal(size=(3, 2, 4, 2))
    an = m.factorial_anova(Y, ["A", "B", "C"])
    rows = [(i, j, k, Y[i, j, k, r]) for i in range(3) for j in range(2) for k in range(4) for r in range(2)]
    ref = anova_lm(sm.ols("y ~ C(a) * C(b) * C(c)", pd.DataFrame(rows, columns=list("abcy"))).fit())
    assert np.isclose(an["A:B:C"]["ss"], ref.loc["C(a):C(b):C(c)", "sum_sq"])
    assert np.isclose(an["A:C"]["F"], ref.loc["C(a):C(c)", "F"])
    assert np.isclose(an["Error"]["ss"], ref.loc["Residual", "sum_sq"])


def test_ss_decomposes_total_unreplicated():
    m = load("04-factorial-experiments", "factorial")
    Y = np.random.default_rng(9).normal(size=(3, 3, 3))
    an = m.factorial_anova(Y, list("ABC"), max_order=2)
    total = sum(r["ss"] for r in an.values())
    assert np.isclose(total, ((Y - Y.mean()) ** 2).sum())


# 05 ---------------------------------------------------------------------------------
def test_two_level_effects_are_regression_coefficients():
    m = load("05-two-level-factorials", "two_level")
    X, labels = m.contrast_matrix(m.full_factorial(4))
    y = np.random.default_rng(10).normal(size=16)
    b, b0 = m.estimate_effects(X, y)
    ref = np.linalg.lstsq(np.column_stack([np.ones(16), X]), y, rcond=None)[0]
    assert np.allclose(ref, np.r_[b0, b]) and len(labels) == 15


def test_lenth_pse_near_sigma_over_sqrt_n():
    m = load("05-two-level-factorials", "two_level")
    rng = np.random.default_rng(11)
    X, _ = m.contrast_matrix(m.full_factorial(5))
    pses = [m.lenth(m.estimate_effects(X, rng.normal(size=32))[0])[0] for _ in range(300)]
    assert abs(np.mean(pses) / (1 / np.sqrt(32)) - 1) < 0.15


# 06 ---------------------------------------------------------------------------------
def test_blocking_confounds_generators_and_products():
    m = load("06-blocking-two-level-factorials", "blocking")
    D, block, lost = m.blocked_design(3, {"B1": "12", "B2": "13"})
    assert lost == ["12", "13", "23"] and np.bincount(block).tolist() == [2, 2, 2, 2]
    for k in ("12", "13", "23"):                        # each lost column is constant within blocks
        x = np.prod(D[:, [int(c) - 1 for c in k]], axis=1)
        assert all(len(set(x[block == b])) == 1 for b in range(4))
    for k in ("1", "2", "3", "123"):                    # the rest are orthogonal to every block
        x = np.prod(D[:, [int(c) - 1 for c in k]], axis=1)
        assert all(x[block == b].sum() == 0 for b in range(4))


# 07 ---------------------------------------------------------------------------------
def test_fraction_resolution_and_aliases_by_brute_force():
    m = load("07-fractional-factorials", "fractional")
    g = {"5": "123", "6": "124"}
    D, names = m.fractional_design(4, g)
    assert m.resolution(g) == 4
    # brute force: every word in the defining relation is a column of all +1
    for w in m.defining_relation(g):
        assert np.all(m.column(D, names, m.fmt(w)) == 1)
    # and no other product of columns is constant
    words = {frozenset(c) for r in range(1, 7) for c in itertools.combinations(names, r)}
    const = {w for w in words if abs(m.column(D, names, "".join(w)).sum()) == len(D)}
    assert const == set(m.defining_relation(g))


def test_foldover_raises_resolution_iii_to_iv():
    m = load("07-fractional-factorials", "fractional")
    D, names = m.fractional_design(3, {"4": "12", "5": "13", "6": "23", "7": "123"})
    F = m.foldover(D)
    for a, b, c in itertools.combinations(names, 3):      # main effects now orthogonal to every 2fi
        assert m.column(F, names, a) @ m.column(F, names, b + c) == 0


# 08 ---------------------------------------------------------------------------------
def test_latin_square_properties_and_anova():
    m = load("08-latin-squares", "latin_square")
    rng = np.random.default_rng(12)
    for l in (3, 4, 5, 6):
        assert m.is_latin(m.randomize_square(m.cyclic_square(l), rng))
    G1, G2 = m.graeco_latin(7)
    assert m.is_latin(G1) and m.is_latin(G2) and m.are_orthogonal(G1, G2)
    sm = pytest.importorskip("statsmodels.formula.api")
    from statsmodels.stats.anova import anova_lm
    import pandas as pd
    L = m.randomize_square(m.cyclic_square(4), rng)
    Y = rng.normal(size=(4, 4))
    df = pd.DataFrame([(i, j, L[i, j], Y[i, j]) for i in range(4) for j in range(4)], columns=list("rcty"))
    ref = anova_lm(sm.ols("y ~ C(r) + C(c) + C(t)", df).fit())
    assert np.isclose(m.latin_anova(Y, L)["F_t"], ref.loc["C(t)", "F"])


# 09 ---------------------------------------------------------------------------------
def test_imbalance_variance_exact_by_enumeration():
    m = load("09-randomization-blocking-replication", "randomization")
    z = np.random.default_rng(13).normal(size=8)
    diffs = [z[list(a)].mean() - np.delete(z, list(a)).mean() for a in itertools.combinations(range(8), 4)]
    assert abs(np.mean(diffs)) < 1e-12 and np.isclose(np.var(diffs), m.imbalance_variance(z))


def test_paired_randomization_test():
    m = load("09-randomization-blocking-replication", "randomization")
    p, ref = m.paired_randomization_test([1.0, 2.0, 3.0, 4.0])
    assert len(ref) == 16 and np.isclose(p, 2 / 16)      # only all + and all - are as extreme


# 10 ---------------------------------------------------------------------------------
def test_expected_mean_squares():
    m = load("10-random-effects", "random_effects")
    rng = np.random.default_rng(14)
    tau = np.array([0.0, 1.0, 2.0])
    sims = [m.rbd_mean_squares(m.simulate_rbd(rng, tau, 5, 1.5, 1.0)) for _ in range(4000)]
    assert abs(np.mean([s["ms_b"] for s in sims]) - (1 + 3 * 1.5 ** 2)) < 0.3
    assert abs(np.mean([s["ms_r"] for s in sims]) - 1) < 0.05
    assert abs(np.mean([s["ms_t"] for s in sims]) - (1 + 5 * 2 / 2)) < 0.3


# 11 ---------------------------------------------------------------------------------
def test_split_plot_ss_add_up_and_type_one_error():
    m = load("11-split-plot-and-repeated-measures", "split_plot")
    rng = np.random.default_rng(15)
    Y = m.simulate(rng, 3, 2, 4, [0, 0], [0, 0, 0, 0], 1.0, 1.0)
    an = m.split_plot_anova(Y)
    assert np.isclose(sum(r["ss"] for r in an.values()), ((Y - Y.mean()) ** 2).sum())
    assert sum(r["df"] for r in an.values()) == Y.size - 1
    rej = np.mean([m.split_plot_anova(m.simulate(rng, 4, 3, 3, [0, 0, 0], [0, 0, 0], 2.0, 0.5))["W"]["p"] < 0.05
                   for _ in range(1500)])
    assert 0.03 < rej < 0.07


# 12 ---------------------------------------------------------------------------------
def test_ancova_variance_ratio():
    m = load("12-variance-reduction-ancova-cuped-cupac", "ancova")
    rng = np.random.default_rng(16)
    dim, anc = [], []
    for _ in range(1500):
        y, z, t = m.simulate(rng, 200, 0.8)
        dim.append(m.diff_in_means(y, t)[0])
        anc.append(m.ancova(y, z, t)[0])
    assert abs(np.var(anc) / np.var(dim) - (1 - 0.8 ** 2)) < 0.06
    assert abs(np.mean(anc) - 0.5) < 0.01


def test_cuped_equals_ancova_and_reduces_variance_by_rho_squared():
    m = load("12-variance-reduction-ancova-cuped-cupac", "cuped")
    rng = np.random.default_rng(17)
    y, x, t = m.simulate_users(rng, 20000)
    d, se, _, theta = m.cuped_test(y, x, t)
    b = np.linalg.lstsq(np.column_stack([np.ones_like(y), t, x - x.mean()]), y, rcond=None)[0]
    assert abs(d - b[1]) < 2e-3 and abs(theta - b[2]) < 1e-2
    rho = np.corrcoef(x, y)[0, 1]
    se0 = m.ttest_delta(y, t)[1]
    assert abs((se / se0) ** 2 - (1 - rho ** 2)) < 0.01


def test_cuped_unbiased_with_any_fixed_theta():
    m = load("12-variance-reduction-ancova-cuped-cupac", "cuped")
    rng = np.random.default_rng(18)
    est = []
    for _ in range(400):
        y, x, t = m.simulate_users(rng, 4000)
        est.append(m.ttest_delta(m.cuped_adjust(y, x, theta=0.3)[0], t)[0])
    truth = 2.0 * np.exp(1.0 + 0.32) * 0.02
    assert abs(np.mean(est) - truth) < 4 * np.std(est) / np.sqrt(400)


def test_cupac_crossfit_beats_cuped_and_stays_unbiased():
    pytest.importorskip("sklearn")
    m = load("12-variance-reduction-ancova-cuped-cupac", "cupac")
    rng = np.random.default_rng(19)
    W, mu = m.make_users(rng, 4000)
    t = (rng.random(4000) < 0.5).astype(float)
    y = m.outcome(rng, mu, t, 0.0)
    f = m.crossfit_predictions(W, y, 3, rng)
    assert np.corrcoef(f, y)[0, 1] ** 2 > np.corrcoef(W[:, -1], y)[0, 1] ** 2 + 0.1
    # null effect: |delta| within 3 se
    d, se, _, _ = m.cuped_test(y, f, t)
    assert abs(d) < 3 * se


# basics -------------------------------------------------------------------------------
def test_basics_match_scipy():
    m = load("basics-variance-and-standard-errors", "basics")
    rng = np.random.default_rng(21)
    a, b = rng.normal(0, 1, 9), rng.normal(0.5, 2, 14)
    p, w = m.pooled_two_sample(a, b), m.welch_two_sample(a, b)
    assert np.isclose(p["p"], stats.ttest_ind(a, b).pvalue)
    assert np.isclose(w["p"], stats.ttest_ind(a, b, equal_var=False).pvalue)
    c = rng.normal(0, 1, 9)
    assert np.isclose(m.paired(a, c)["p"], stats.ttest_rel(c, a).pvalue)
    assert np.isclose(m.se_mean(a), stats.sem(a))


def test_pooled_variance_is_anova_mse_and_contrast_se():
    m = load("basics-variance-and-standard-errors", "basics")
    crd = load("02-completely-randomized-designs", "crd")
    rng = np.random.default_rng(22)
    g = np.repeat(np.arange(3), [4, 6, 5])
    y = rng.normal(size=len(g))
    an = crd.one_way_anova(y, g)
    groups = [(np.sum(g == k), m.sample_var(y[g == k])) for k in range(3)]
    c = np.array([1.0, -0.5, -0.5])
    assert np.isclose(m.contrast_se(groups, c), crd.contrast(an, c)["se"])


def test_variance_of_difference_and_lift_by_simulation():
    m = load("basics-variance-and-standard-errors", "basics")
    rng = np.random.default_rng(23)
    lifts, ses = [], []
    for _ in range(2000):
        yT, yC = rng.exponential(11, 400), rng.exponential(10, 400)
        l, s = m.relative_lift(yT, yC)
        lifts.append(l)
        ses.append(s)
    assert abs(np.mean(ses) / np.std(lifts) - 1) < 0.08


# cluster-robust standard errors -------------------------------------------------------
def test_hc_and_cluster_cov_match_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    m = load("01-linear-models", "robust_se")
    rng = np.random.default_rng(26)
    X, y, cl = m.simulate_clustered(rng, 15, 8, 0.3, tau=0.2)
    X = np.column_stack([X, rng.normal(size=len(y))])
    beta, e = m.ols_resid(X, y)
    assert np.allclose(m.hc_cov(X, e, "HC1"), sm.OLS(y, X).fit(cov_type="HC1").cov_params())
    assert np.allclose(m.hc_cov(X, e, "HC2"), sm.OLS(y, X).fit(cov_type="HC2").cov_params())
    ref = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": cl}).cov_params()
    assert np.allclose(m.cluster_cov(X, e, cl, "CR1")[0], ref)


def test_cr2_with_singleton_clusters_is_hc2():
    m = load("01-linear-models", "robust_se")
    rng = np.random.default_rng(27)
    X = np.column_stack([np.ones(30), rng.normal(size=(30, 2))])
    y = rng.normal(size=30)
    _, e = m.ols_resid(X, y)
    assert np.allclose(m.cluster_cov(X, e, np.arange(30), "CR2")[0], m.hc_cov(X, e, "HC2"))


def test_ols_algebra_covariance_route_and_duplication():
    sm = pytest.importorskip("statsmodels.api")
    m = load("01-linear-models", "ols_algebra")
    rng = np.random.default_rng(7)
    n = 12
    Z = rng.normal(size=(n, 2))
    X = np.column_stack([np.ones(n), Z])
    y = X @ [1, 2, -1] + rng.normal(size=n)
    fit, ref = m.ols(X, y), sm.OLS(y, X).fit()
    assert np.allclose(fit["beta"], ref.params) and np.allclose(fit["se"], ref.bse)
    b0, slopes = m.slopes_from_covariances(Z, y)
    assert np.allclose(np.r_[b0, slopes], fit["beta"])
    x = rng.normal(size=n)
    assert np.isclose(m.ols(x[:, None], y)["beta"][0], x @ y / (x @ x))
    dup = m.ols(*m.duplicate_rows(X, y))
    assert np.allclose(dup["beta"], fit["beta"])
    ratio = dup["se"] / fit["se"]
    assert np.allclose(ratio, m.duplication_se_ratio(n, 3)) and ratio[0] < 1 / np.sqrt(2)


def test_se_shrinks_with_predictor_spread_and_tracks_sampling_sd():
    m = load("01-linear-models", "ols_algebra")
    rng = np.random.default_rng(8)
    Z = rng.normal(size=(40, 3))
    Z[:, 1] += 0.8 * Z[:, 0]
    X = np.column_stack([np.ones(40), Z])
    y = X @ [0, 1, 1, 1] + rng.normal(size=40)
    fit = m.ols(X, y)
    for j in range(3):
        assert np.isclose(m.se_from_spread(Z, fit["sigma2"], j), fit["se"][j + 1])
    Z2 = Z.copy()
    Z2[:, 2] *= 2
    assert np.isclose(m.se_from_spread(Z2, fit["sigma2"], 2), fit["se"][3] / 2)
    narrow, wide = m.sd_vs_se(x_sd=0.5, reps=1500), m.sd_vs_se(x_sd=2.0, reps=1500)
    assert np.isclose(wide["mean_se"], narrow["mean_se"] / 4, rtol=0.02)
    for r in (narrow, wide):
        assert abs(r["sd_of_slopes"] / r["theory_sd"] - 1) < 0.06
        assert abs(r["mean_se"] / r["theory_sd"] - 1) < 0.03
        assert r["sd_of_se"] < 0.2 * r["mean_se"]


def test_vif_and_breusch_pagan_match_statsmodels():
    pytest.importorskip("statsmodels.api")
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    m = load("01-linear-models", "ols_algebra")
    rng = np.random.default_rng(9)
    Z = rng.normal(size=(150, 3))
    Z[:, 2] = 0.9 * Z[:, 0] + 0.3 * rng.normal(size=150)
    X = np.column_stack([np.ones(150), Z])
    ref_vif = [variance_inflation_factor(X, j) for j in range(1, 4)]
    assert np.allclose(m.vif(Z), ref_vif)
    y = X @ [1, 1, 0, 0] + rng.normal(size=150) * np.exp(0.7 * Z[:, 0])
    e = m.ols(X, y)["resid"]
    lm, p = m.breusch_pagan(X, e)
    ref = het_breuschpagan(e, X)
    assert np.isclose(lm, ref[0]) and np.isclose(p, ref[1]) and p < 0.01


def test_cluster_by_user_matches_delta_method():
    m = load("12-variance-reduction-ancova-cuped-cupac", "cluster_randomized")
    r = load("01-linear-models", "robust_se")
    clicks, t, uid = m.simulate_sessions(np.random.default_rng(28))
    X = np.column_stack([np.ones_like(clicks), t])
    _, e = r.ols_resid(X, clicks)
    se_cr = np.sqrt(r.cluster_cov(X, e, uid, "CR0")[0][1, 1])
    _, se_d = m.delta_method_ratio_se(clicks, uid, t)
    assert abs(se_cr / se_d - 1) < 0.01


def test_worked_examples_numbers():
    w = load("basics-variance-and-standard-errors", "worked_examples")
    r = w.ex1_mean_sd_se()
    assert (r["mean"], r["ss"], r["var"], r["var_n"]) == (8, 40, 10, 8) and np.isclose(r["se"], np.sqrt(2))
    r = w.ex3_two_groups()
    assert np.isclose(r["pooled"]["sp"] ** 2, 15.2) and np.isclose(r["welch"]["se"], np.sqrt(2 + 18.666666 / 7), atol=1e-4)
    assert np.isclose(w.ex4_paired()["var_d"], 0.7)
    r = w.ex5_contrast()
    assert (r["est"], r["se"], r["t"]) == (6, 1.5, 4)
    assert np.isclose(w.ex7_lift()["var"], 0.000841)
    r = w.ex9_cluster_robust()
    assert np.allclose([r["se_CR0"] ** 2, r["se_CR1"] ** 2, r["se_CR2"] ** 2, r["se_means"] ** 2],
                       [2.5, 2.5 * 4 / 3 * 7 / 6, 5.0, 5.0])


# 13 -----------------------------------------------------------------------------------
def test_thompson_prob_b_beats_a_matches_monte_carlo_and_worked_example():
    m = load("13-adaptive-experiments-bandits", "bandits")
    w = m.worked_example()
    pb = m.prob_best([3, 6], [7, 6], np.random.default_rng(30), draws=400_000)[1]
    assert abs(pb - w["thompson_P_B"]) < 0.005 and abs(w["thompson_P_B"] - 0.815) < 0.001
    assert np.isclose(w["greedy_P_B"], 0.95)
    # Thompson's allocation frequency equals P(best | data)
    rng = np.random.default_rng(31)
    n, s = np.tile([10.0, 12.0], (100_000, 1)), np.tile([3.0, 6.0], (100_000, 1))
    assert abs((m.choose_thompson(n, s, 22, rng) == 1).mean() - w["thompson_P_B"]) < 0.01


def test_bandit_regret_uniform_closed_form_and_thompson_lower():
    m = load("13-adaptive-experiments-bandits", "bandits")
    rng = np.random.default_rng(32)
    p, T = np.array([0.1, 0.2, 0.3]), 2000
    _, _, reg_u, _ = m.simulate(m.choose_uniform, p, T, 300, rng)
    assert abs(reg_u.mean() - T * (p.max() - p.mean())) < 4 * reg_u.std() / np.sqrt(300)
    _, _, reg_t, _ = m.simulate(m.choose_thompson, p, T, 300, rng)
    _, _, reg_g, _ = m.simulate(m.choose_greedy, p, T, 300, rng, eps=0.0)
    assert reg_t.mean() < 0.25 * reg_u.mean() and reg_t.mean() < reg_g.mean()


def test_adaptive_allocation_biases_arm_means_downward():
    m = load("13-adaptive-experiments-bandits", "bandits")
    rng = np.random.default_rng(33)
    p = np.array([0.3, 0.5])
    err = {}
    for name, pol in [("uniform", m.choose_uniform), ("thompson", m.choose_thompson)]:
        n, s, _, _ = m.simulate(pol, p, 300, 2000, rng)
        e = s[:, 0] / np.maximum(n[:, 0], 1) - p[0]
        err[name] = (e.mean(), e.std() / np.sqrt(len(e)))
    assert abs(err["uniform"][0]) < 4 * err["uniform"][1]
    assert err["thompson"][0] < -4 * err["thompson"][1]


# 14 online A/B testing ----------------------------------------------------------------------
AB = "14-online-ab-testing"


def test_power_mde_inverts_sample_size_and_delta_method_matches_bootstrap():
    m = load(f"{AB}/01-power-and-ratio-metrics", "power")
    sigma = np.sqrt(0.4 * 0.6)
    for q in (0.5, 0.05):
        n = m.n_total(sigma, 0.002, q)
        assert abs(m.mde(sigma, n, q) - 0.002) < 1e-6
        assert abs(m.power_at(0.002, sigma, n, q) - 0.8) < 1e-3
    rng = np.random.default_rng(140)
    c, v = m.simulate_ctr(rng, 5000)
    r, se = m.ratio_delta(c, v)
    idx = rng.integers(len(c), size=(2000, len(c)))
    boot = c[idx].sum(axis=1) / v[idx].sum(axis=1)
    assert abs(se / boot.std() - 1) < 0.08 and se > 1.3 * m.ratio_naive(c, v)[1]


def test_srm_matches_scipy_chisquare_and_flags_selective_loss():
    m = load(f"{AB}/02-trustworthiness-srm-and-aa", "srm")
    counts = [50_310, 49_690]
    chi2, p = m.srm_test(counts)
    ref = stats.chisquare(counts)
    assert np.isclose(chi2, ref.statistic) and np.isclose(p, ref.pvalue)
    chi2, p = m.srm_test([200, 750, 50], [0.2, 0.75, 0.05])
    ref = stats.chisquare([200, 750, 50], [200, 750, 50])
    assert np.isclose(p, ref.pvalue)
    y, w = m.simulate_with_crash(np.random.default_rng(141), 400_000, crash_rate=0.3)
    assert m.srm_test([(w == 1).sum(), (w == 0).sum()])[1] < 1e-6


def test_group_sequential_constants_and_msprt_control_alpha():
    m = load(f"{AB}/03-peeking-and-sequential-tests", "sequential")
    # published constants for K = 5, alpha = 0.05 (Jennison & Turnbull 2000, Tables 2.1, 2.3)
    assert abs(m.group_sequential_constant(5, kind="pocock") - 2.413) < 0.02
    assert abs(m.group_sequential_constant(5, kind="obf") - 2.040) < 0.02
    rng = np.random.default_rng(142)
    d, v, z = m.z_paths(rng, 20_000, 100, 200)
    assert (np.abs(z) >= 1.96).any(axis=1).mean() > 0.25            # peeking inflates
    assert (m.always_valid_p(d, v, tau=0.05) <= 0.05).any(axis=1).mean() < 0.05


def test_interference_user_randomization_biased_cluster_not():
    m = load(f"{AB}/04-interference", "interference")
    rng = np.random.default_rng(143)
    city, demand, supply = m.market_world(rng, n_cities=200, users_per_city=300)
    gte = m.market_gte(city, demand, supply, rng)
    w = (rng.random(city.size) < 0.5).astype(float)
    d, se = m.user_test(m.marketplace(rng, w, city, demand, supply), w)
    assert d - gte > 6 * se
    ests = []
    for _ in range(40):
        wc = (rng.random(200) < 0.5).astype(float)[city]
        ests.append(m.cluster_means_test(m.marketplace(rng, wc, city, demand, supply), wc, city)[0])
    assert abs(np.mean(ests) - gte) < 4 * np.std(ests) / np.sqrt(40)


def test_surrogate_index_logistic_unbiased_and_holdout_flags_novelty():
    import statsmodels.api as sm
    m = load(f"{AB}/05-metric-alignment-surrogate-index", "surrogate_index")
    rng = np.random.default_rng(144)
    Xh, Sh, Yh = m.historical_data(rng, n=100_000)
    idx = m.SurrogateIndex().fit(Xh, Sh, Yh)
    ref = sm.Logit(Yh, idx.design(Xh, Sh)).fit(disp=0).params
    assert np.allclose(idx.beta, ref, atol=1e-6)
    scA = m.SCENARIOS["A: assumptions hold"]
    truth = m.true_effect(scA, rng, n=400_000)
    X, S, Y, w = m.experiment(rng, scA, n=200_000)
    est, se = m.surrogate_effect(idx, X, S, w)
    assert abs(est - truth) < 4 * se
    single = m.SurrogateIndex([0]).fit(Xh, Sh, Yh)
    assert m.surrogate_effect(single, X, S, w)[0] < 0 < truth            # one surrogate: wrong sign
    hA = m.holdout_check(idx, X, S, Y, w)
    assert np.isclose(hA["gap"], hA["realized"] - hA["predicted"])
    X, S, Y, w = m.experiment(rng, m.SCENARIOS["B: novelty effect (surrogacy fails)"], n=200_000, share_treated=0.9)
    assert m.holdout_check(idx, X, S, Y, w)["p_gap"] < 1e-4


def test_novelty_exposure_age_fit_recovers_steady_state():
    m = load(f"{AB}/06-novelty-and-time-dynamics", "novelty")
    rng = np.random.default_rng(145)
    n = 40_000
    u, d, wr, age, y, _ = m.simulate(rng, n, 28, tau0=0.4, tau_inf=0.05, lam=3.0)
    la = m.lift_by_age(u, wr, age, y, n, 20)
    p, _ = m.fit_decay(np.arange(21), la[:, 0], la[:, 1])
    assert abs(p[1] - 0.05) < 0.03 and abs(p[0] - 0.4) < 0.05
    assert m.user_level_lift(u, wr, y, d < 3, n)[0] > 0.3                # the 3-day dashboard number


def test_guardrails_holm_matches_statsmodels_and_ramp_limits_exposure():
    from statsmodels.stats.multitest import multipletests
    m = load(f"{AB}/07-guardrails-and-ramping", "guardrails")
    rng = np.random.default_rng(146)
    for _ in range(200):
        p = rng.random(8) ** 3
        assert np.array_equal(m.holm(p), multipletests(p, 0.05, "holm")[0])
    assert m.non_inferiority(-0.002, 0.003, 0.01)[1] and not m.non_inferiority(-0.002, 0.006, 0.01)[1]
    ramp = m.ramp(rng, -0.02, reps=5000)
    straight = m.ramp(rng, -0.02, stages=((0.5, 1), (0.5, 2), (0.5, 3), (0.5, 7)), reps=5000)
    assert ramp["exposure"] < 0.3 * straight["exposure"] and ramp["p_complete"] == 0


def test_search_metrics_delta_se_and_conflicting_scenarios():
    m = load(f"{AB}/08-metrics-search-and-recommendations", "metrics")
    rng = np.random.default_rng(150)
    y = rng.exponential(1.0, 5000)
    r, se = m.ratio_delta(y, np.ones_like(y))                          # denominator 1: plain mean and its SE
    assert np.isclose(r, y.mean()) and np.isclose(se, y.std(ddof=1) / np.sqrt(y.size))
    n = 40_000
    ctrl = m.simulate_users(rng, m.user_rates(rng, n), m.CONTROL)
    a = m.metric_table(ctrl, m.simulate_users(rng, m.user_rates(rng, n), m.SCENARIOS["A: clickbait snippets"]))
    for k, sign in (("CTR (clicks / query)", 1), ("reformulation rate (/ query)", 1),
                    ("mean dwell per click (s)", -1), ("conversions per user", -1), ("task success rate", -1)):
        assert a[k]["diff"] * sign > 0 and a[k]["p"] < 1e-3, k
    b = m.metric_table(ctrl, m.simulate_users(rng, m.user_rates(rng, n), m.SCENARIOS["B: answers on the results page"]))
    assert b["CTR (clicks / query)"]["diff"] < 0 < b["task success rate"]["diff"]     # good abandonment
    aa = m.metric_table(ctrl, m.simulate_users(rng, m.user_rates(rng, n), m.CONTROL))
    assert sum(r["p"] < 0.001 for r in aa.values()) == 0


def test_mixed_results_playbook_checks_and_decision():
    from statsmodels.stats.multitest import multipletests
    m = load(f"{AB}/09-mixed-results-playbook", "mixed_results")
    rng = np.random.default_rng(151)
    for _ in range(200):
        p = rng.random(11) ** 3
        assert np.array_equal(m.holm(p), multipletests(p, 0.05, "holm")[0])
    assert np.isclose(m.srm_test(50_310, 49_690)[1], stats.chisquare([50_310, 49_690]).pvalue)
    assert m.classify(0.0, 0.001, 0.01).startswith("flat")
    assert m.classify(0.0, 0.02, 0.01).startswith("inconclusive")
    assert m.classify(0.005, 0.001, 0.01) == "real but too small to matter"
    assert m.classify(0.05, 0.001, 0.01) == "real and practically meaningful"
    n = 60_000
    ctrl, trt = m.simulate_weeks(rng, n, False), m.simulate_weeks(rng, n, True)
    rows = m.analyse(ctrl, trt)["rows"]
    ctr, succ = rows["CTR (clicks / query)"], rows["task success rate"]
    assert ctr["time"] == "novelty (fading)" and ctr["lift_w1"] > 2 * ctr["lift_w2"] > 0
    assert succ["lift_w1"] < 0 < succ["lift_w2"] and succ["time"] == "primacy (recovering)"
    keep = rng.random(n) > 0.05
    assert m.analyse(ctrl, [m.subset(w, keep) for w in trt])["decision"].startswith("STOP")


GEO = f"{AB}/10-geo-experiments-clustered-variance"


def test_geo_ols_matches_order_level_sandwich():
    m = load(GEO, "geo_variance")
    r = load("01-linear-models", "robust_se")
    rng = np.random.default_rng(161)
    G = 12
    sizes = rng.poisson(15, G) + 3
    y, geo, t = m.simulate_orders(rng, sizes, 0.1, beta=0.3)
    x = rng.normal(size=G)                                   # a geo-level covariate (pre-period metric)
    Xg = np.column_stack([np.ones(G), t, x])
    X = Xg[geo]
    mm, ybar, wss = m.geo_sums(y, geo, G)
    beta, V = m.geo_ols(Xg, mm, ybar, wss)
    b, e = r.ols_resid(X, y)
    assert np.allclose(beta, b)
    assert np.allclose(V["IID"], r.classic_cov(X, e))
    assert np.allclose(V["HC1"], r.hc_cov(X, e, "HC1"))
    for kind in ("CR0", "CR1", "CR2"):
        assert np.allclose(V[kind], r.cluster_cov(X, e, geo, kind)[0]), kind
    # the wild bootstrap's observed statistic is the CR1 t
    _, t_obs = m.wild_cluster_bootstrap_p(Xg, mm, ybar, B=9, rng=rng)
    assert np.isclose(t_obs, beta[1] / np.sqrt(V["CR1"][1, 1]))


def test_design_effect_and_effective_n():
    m = load(GEO, "geo_variance")
    rows = m.section_design_effect(np.random.default_rng(162), rho=0.05, n_geos=4000)
    for row in rows:
        assert abs(row["simulated"] / row["clustered"] - 1) < 0.1      # sd of a variance ratio ~ sqrt(2/4000)
    assert np.isclose(m.effective_n(20, 1, 0.05), 20)
    assert abs(m.effective_n(20, 10 ** 7, 0.05) - 20 / 0.05) < 1e-3     # -> G / rho, not G


def test_zero_sum_geo_correlation_and_variance():
    m = load(GEO, "geo_variance")
    rng = np.random.default_rng(163)
    G, mm, gamma = 40_000, 5, 0.8
    u, geo = m.simulate_zero_sum(rng, G, mm, gamma)
    U = u.reshape(G, mm)
    rho_hat = np.corrcoef(U[:, 0], U[:, 1])[0, 1]
    assert abs(rho_hat - m.zero_sum_rho(mm, gamma)) < 0.02 and rho_hat >= -1 / (mm - 1) - 0.02
    assert abs(U.mean(1).var() / ((1 - gamma) ** 2 / mm) - 1) < 0.05
    v_u = 1 - (2 * gamma - gamma ** 2) / mm
    assert np.isclose((1 - gamma) ** 2 / mm, v_u / mm * m.design_effect(mm, m.zero_sum_rho(mm, gamma)))


def test_geo_randomization_inference_and_wild_bootstrap():
    m = load(GEO, "geo_variance")
    rng = np.random.default_rng(164)
    G = 10
    perms = m.all_assignments(G, 5)
    assert perms.shape == (252, G) and np.all(perms.sum(1) == 5)
    y, geo, t = m.simulate_orders(rng, rng.poisson(50, G) + 5, 0.02, beta=5.0)
    mm, ybar, _ = m.geo_sums(y, geo, G)
    p, diff = m.randomization_p(t, mm, ybar, perms)
    assert np.isclose(p, 2 / 252) and abs(diff - 5) < 1    # only the observed split and its mirror are as extreme
    assert m.wild_cluster_bootstrap_p(np.column_stack([np.ones(G), t]), mm, ybar, rng=rng)[0] < 0.01
    # null: p-values roughly uniform
    ps = []
    for _ in range(300):
        y, geo, t = m.simulate_orders(rng, rng.poisson(50, G) + 5, 0.05)
        mm, ybar, _ = m.geo_sums(y, geo, G)
        ps.append(m.randomization_p(t, mm, ybar, perms)[0])
    assert 0.02 < np.mean(np.array(ps) < 0.05) < 0.1


# 14.11 ------------------------------------------------------------------------------
PU = "14-online-ab-testing/11-product-metrics-and-power-user-bias"


def test_power_user_ratio_se_and_weights():
    m = load(PU, "power_users")
    rng = np.random.default_rng(171)
    assert m.weekly_equivalents() == 126
    # delta-method SE of sum(num)/sum(den) matches the spread over replications
    reps = [m.ratio_and_se(a["successes"], a["sessions"]) for a in (m.simulate(rng, 4000) for _ in range(300))]
    est, se = np.array(reps).T
    assert abs(est.std(ddof=1) / se.mean() - 1) < 0.12
    # power users: 10% of users, most of the minutes; log and capping shrink their weight
    w = m.implied_weights(m.simulate(rng, 50_000))
    assert w["power"]["minutes"] > 0.6 and w["casual"]["minutes"] < 0.06
    assert w["power"]["log_minutes"] < w["power"]["capped"] < w["power"]["minutes"]


def test_power_user_scenarios_volume_vs_user_level():
    m = load(PU, "power_users")
    rng = np.random.default_rng(172)
    ctrl = m.simulate(rng, 60_000)
    # A/A: nothing is wildly significant
    aa = m.analyse(ctrl, m.simulate(rng, 60_000))
    assert all(p > 1e-4 for _, _, p in aa.values())
    # A: volume up, user-level down, casual guardrail fails
    a = m.simulate(rng, 60_000, "A: tuned for heavy listeners")
    ra = m.analyse(ctrl, a)
    assert ra["minutes per user"][0] > 0 and ra["users with >= 1 success"][0] < 0
    assert not m.casual_guardrail(ctrl, a)[0]
    # B: minutes inflated, per-user success flat
    rb = m.analyse(ctrl, m.simulate(rng, 60_000, "B: autoplay keeps playing"))
    assert rb["minutes per user"][0] > 0.1 and abs(rb["per-user success rate"][0]) < 0.02
    # C: everything up and the guardrail passes
    c = m.simulate(rng, 60_000, "C: better for everyone")
    assert all(v[0] > 0 for v in m.analyse(ctrl, c).values()) and m.casual_guardrail(ctrl, c)[0]


# 14.12 ------------------------------------------------------------------------------
FG = "14-online-ab-testing/12-factorial-geo-design"


def test_factorial_geo_contrasts_and_design_arithmetic():
    m = load(FG, "factorial_geo")
    rng = np.random.default_rng(1212)
    d = m.simulate(rng, 80, "synergy (better together)")
    # cell-means regression = raw DiD cell means; HC2 matches a direct per-cell formula
    means, cov = m.estimate(d, "did")
    y = d["post"] - d["pre"]
    raw = np.array([y[d["cell"] == c].mean() for c in m.CELLS])
    assert np.allclose(means, raw)
    hc2 = np.array([y[d["cell"] == c].var(ddof=1) / (d["cell"] == c).sum() for c in m.CELLS])
    assert np.allclose(np.diag(cov), hc2)
    # every cell gets exactly one geo per block of four
    assert all((d["cell"] == c).sum() == 20 for c in m.CELLS)
    # SE ratios 1 : sqrt(2) : 2, and the interaction needs 4x the geos of the main effect
    f = {k: m.contrast_se_factor(w, 1) for k, w in m.CONTRASTS.items()}
    assert np.isclose(f["billboards main effect (avg)"], 1) and np.isclose(f["interaction (A - B) - (C - D)"], 2)
    w = m.CONTRASTS
    ratio = m.geos_needed(0.03, 0.06, w["interaction (A - B) - (C - D)"]) / m.geos_needed(
        0.03, 0.06, w["billboards main effect (avg)"])
    assert 3.8 < ratio < 4.2
    # truth: A - B = tau_b + tau_bd; interaction = tau_bd
    t = m.truth("overlap (billboards redundant with digital)")
    s = m.SCENARIOS["overlap (billboards redundant with digital)"]
    assert np.isclose(t["billboards | digital on  (A - B)"], s["tau_b"] + s["tau_bd"])
    assert np.isclose(t["interaction (A - B) - (C - D)"], s["tau_bd"])


def test_factorial_geo_unbiased_and_did_beats_post_only():
    m = load(FG, "factorial_geo")
    rng = np.random.default_rng(1213)
    scen = "overlap (billboards redundant with digital)"
    tr = m.truth(scen)
    reps = [m.analyse(m.simulate(rng, 80, scen)) for _ in range(300)]
    for k in m.CONTRASTS:
        est = np.array([r[k][0] for r in reps])
        se = np.array([r[k][1] for r in reps])
        assert abs(est.mean() - tr[k]) < 3 * est.std() / np.sqrt(len(est))
        assert abs(est.std(ddof=1) / se.mean() - 1) < 0.15
    d = m.simulate(rng, 80)
    k = "billboards | digital on  (A - B)"
    se = {meth: m.analyse(d, meth)[k][1] for meth in ("post", "did", "ancova")}
    assert se["did"] < se["post"] / 5 and se["ancova"] < 1.1 * se["did"]
    # without C, A - B is still estimated (tau_b + tau_bd)
    three = m.three_cell_design(rng, 81, "synergy (better together)")
    s = m.SCENARIOS["synergy (better together)"]
    e, se3, _ = three["billboards | digital on  (A - B)"]
    assert abs(e - (s["tau_b"] + s["tau_bd"])) < 4 * se3


# 14.13 ------------------------------------------------------------------------------
IL = "14-online-ab-testing/13-interleaving-rankers"


def test_team_draft_worked_example_and_random_click_fairness():
    m = load(IL, "interleaving")
    rng = np.random.default_rng(1313)
    page, team = m.team_draft([1, 2, 3, 4], [2, 5, 1, 6], 4, rng, coins=[True, True])
    assert page == [1, 2, 3, 5] and team == ["A", "B", "A", "B"]
    assert m.tdi_outcome(team, [d in (3, 5) for d in page]) == 0          # one click each: a tie
    # every page is a permutation of distinct docs, and each round gives one slot to each team
    for _ in range(200):
        a, b = list(rng.permutation(12)), list(rng.permutation(12))
        page, team = m.team_draft(a, b, 10, rng)
        assert len(set(page)) == 10 and team.count("A") == team.count("B") == 5
    # random clicks: team draft is fair, balanced interleaving is not, on the same pair
    a, b = [0, 1, 2, 3], [1, 2, 3, 0]
    assert abs(m.expected_outcome_random_clicks(a, b, 4, "tdi")) < 1e-12
    assert m.expected_outcome_random_clicks(a, b, 4, "balanced") > 0.2


def test_probabilistic_interleaving_credit_is_exact_and_fair():
    m = load(IL, "interleaving")
    rng = np.random.default_rng(1314)
    for _ in range(50):
        q = rng.random(8)
        cl = list(rng.random(8) < 0.5)
        assert np.isclose(m.pi_outcome(q, cl), m.pi_outcome_bruteforce(q, cl))
    # q is the exact posterior P(slot from A | page): with identical rankers every q is 1/2
    page, q = m.probabilistic(list(range(10)), list(range(10)), 6, rng)
    assert np.allclose(q, 0.5) and len(set(page)) == 6
    # random clicks (independent of the docs): the mean PI outcome is ~0 even for very different rankers
    a, b = list(range(10)), list(range(10))[::-1]
    o = []
    for _ in range(4000):
        page, q = m.probabilistic(a, b, 6, rng)
        o.append(m.pi_outcome(q, list(rng.random(6) < 0.3)))
    assert abs(np.mean(o)) < 4 * np.std(o) / np.sqrt(len(o))


def test_interleaving_needs_less_traffic_and_agrees_in_direction():
    m = load(IL, "interleaving")
    rng = np.random.default_rng(1315)
    s = m.simulate(rng, 4000, 1.0, 0.6, methods=("tdi",))
    assert s["tdi"].mean() > 4 * s["tdi"].std() / np.sqrt(4000)               # B (better) wins
    n_ab = m.n_needed_ab(s["sat_A"].mean(), s["sat_B"].mean())
    assert m.n_needed_interleaving(s["tdi"]) < n_ab / 2
    r = m.simulate(rng, 4000, 0.6, 1.0, methods=("tdi",))                      # roles swapped: A wins
    assert r["tdi"].mean() < -4 * r["tdi"].std() / np.sqrt(4000)
