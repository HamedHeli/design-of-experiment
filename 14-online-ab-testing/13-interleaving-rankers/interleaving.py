"""Interleaving for comparing two rankers: team draft, balanced and probabilistic interleaving, and the
traffic an interleaved test needs compared with an A/B test. Not in the STAT 404 notes.

The design
    An A/B test shows each user (or impression) the full page of ONE ranker. An interleaved test shows ONE page
    that mixes the two rankings, remembers which ranker supplied each item, and asks which ranker's items the
    user clicked. Every impression is a within-subject comparison: the same user, the same query, the same
    moment, both treatments. It is the paired design of the course (ch. 3, randomized blocks with the
    impression as the block) taken to its limit.

Methods
    team draft (TDI)        Radlinski, Kurup & Joachims (2008). In each round a coin decides which ranker picks
                            first; each ranker then adds its highest-ranked item not yet on the page. Each item
                            belongs to the team that picked it. Credit: clicks on A's items vs clicks on B's.
    balanced (BI)           Joachims (2002/2003). One coin decides who leads; the page is a merge of the two
                            lists in rank order. Credit: the lowest clicked item fixes a depth k; count clicked
                            items in the top k of A and of B. Biased under random clicks (shown below).
    probabilistic (PI)      Hofmann, Whiteson & de Rijke (2011). Each ranker becomes a softmax over its ranks,
                            P(d) proportional to 1 / rank(d)^tau. For each slot a coin picks a ranker, which
                            samples an item from its softmax over the items not yet placed. Credit is computed
                            by marginalising over every team assignment that could have produced the page.

Impression outcome      o = sign(clicks credited to B - clicks credited to A)  in {-1, 0, +1}  (0 = tie)
Test                    the mean of o over impressions, with a t test; or a sign (binomial) test on non-ties.

Simulation (one impression = a fresh query and a fresh user)
    20 candidate documents with relevance rel_d ~ Beta(0.6, 2.5), a query difficulty and a user clickiness.
    Ranker X scores rel_d + N(0, sigma_X); a smaller sigma means a better ranker. 10 slots are shown.
    Click model (dependent click model): the user scans from the top; at each examined slot clicks with prob
    min(1, clickiness * rel_d); after a click stops (is satisfied) with prob rel_d; continues to the next slot
    with prob 0.85.
    A/B metric: satisfied = the impression ends in a satisfied click (the goal metric of 14.08).

Run:  python 14-online-ab-testing/13-interleaving-rankers/interleaving.py
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy import stats

N_DOCS, K_SLOTS = 20, 10
CONTINUE = 0.85
TAU = 3.0  # PI softmax sharpness (Hofmann et al. use 3)


# ----------------------------------------------------------------------------------------------- interleavers
def team_draft(a, b, k, rng, coins=None):
    """Team draft interleaving. a, b: rankings (lists of doc ids). Returns (page, team) with team in {'A','B'}.

    coins: optional list of booleans, one per round, True = A picks first (to reproduce a worked example).
    """
    page, team, placed = [], [], set()
    ia = ib = 0
    rnd = 0
    while len(page) < k:
        a_first = coins[rnd] if coins is not None else rng.random() < 0.5
        rnd += 1
        for who in (("A", "B") if a_first else ("B", "A")):
            if len(page) >= k:
                break
            lst, i = (a, ia) if who == "A" else (b, ib)
            while i < len(lst) and lst[i] in placed:
                i += 1
            if i == len(lst):
                continue
            page.append(lst[i]); team.append(who); placed.add(lst[i])
            if who == "A":
                ia = i + 1
            else:
                ib = i + 1
        if ia >= len(a) and ib >= len(b):
            break
    return page, team


def tdi_outcome(team, clicked):
    """+1 if B's team got more clicks, -1 if A's did, 0 for a tie."""
    ca = sum(1 for t, c in zip(team, clicked) if c and t == "A")
    cb = sum(1 for t, c in zip(team, clicked) if c and t == "B")
    return int(np.sign(cb - ca))


def balanced(a, b, k, a_first):
    """Balanced interleaving: one coin (a_first) for the whole page; merge keeping both prefixes balanced."""
    page, placed = [], set()
    ka = kb = 0
    while len(page) < k and (ka < len(a) or kb < len(b)):
        take_a = (ka < kb) or (ka == kb and a_first)
        if take_a and ka < len(a):
            d = a[ka]; ka += 1
        elif kb < len(b):
            d = b[kb]; kb += 1
        else:
            d = a[ka]; ka += 1
        if d not in placed:
            page.append(d); placed.add(d)
    return page


def balanced_outcome(page, a, b, clicked):
    """Balanced-interleaving credit: depth k = first depth at which the lowest clicked doc appears in A or B."""
    clicks = [d for d, c in zip(page, clicked) if c]
    if not clicks:
        return 0
    low = clicks[-1]
    ra = a.index(low) + 1 if low in a else np.inf
    rb = b.index(low) + 1 if low in b else np.inf
    k = int(min(ra, rb))
    ha = sum(1 for d in clicks if d in a[:k])
    hb = sum(1 for d in clicks if d in b[:k])
    return int(np.sign(hb - ha))


def _softmax_over_ranks(ranking, tau=TAU):
    r = np.empty(len(ranking))
    r[np.asarray(ranking)] = np.arange(1, len(ranking) + 1)  # r[doc] = rank of doc
    return 1.0 / r ** tau  # unnormalised weight of each doc id


def probabilistic(a, b, k, rng, tau=TAU):
    """Probabilistic interleaving. Returns (page, q) with q[i] = P(slot i came from A | page)."""
    wa, wb = _softmax_over_ranks(a, tau), _softmax_over_ranks(b, tau)
    remaining = np.ones(len(a), dtype=bool)
    page, q = [], []
    for _ in range(k):
        pa = wa * remaining; pa /= pa.sum()
        pb = wb * remaining; pb /= pb.sum()
        p = pa if rng.random() < 0.5 else pb
        d = min(int(np.searchsorted(np.cumsum(p), rng.random() * p.sum(), side="right")), len(p) - 1)
        # P(A chose d) and P(B chose d) given the docs still available: the assignment posterior factorises
        q.append(pa[d] / (pa[d] + pb[d]))
        page.append(d); remaining[d] = False
    return page, np.array(q)


def pi_outcome(q, clicked):
    """Expected outcome E[sign(B clicks - A clicks)], marginalising the team of every clicked slot.

    Each clicked slot is A with prob q_i independently, so the click difference is a sum of independent +-1
    variables: its distribution is built by convolution (exact; no Monte Carlo).
    """
    dist = {0: 1.0}
    for qi, c in zip(q, clicked):
        if not c:
            continue
        new = {}
        for v, p in dist.items():
            new[v - 1] = new.get(v - 1, 0.0) + p * qi        # clicked slot credited to A
            new[v + 1] = new.get(v + 1, 0.0) + p * (1 - qi)  # credited to B
        dist = new
    return sum(p for v, p in dist.items() if v > 0) - sum(p for v, p in dist.items() if v < 0)


def pi_outcome_bruteforce(q, clicked):
    """Same as pi_outcome by enumerating all 2^k team assignments (for the tests)."""
    idx = [i for i, c in enumerate(clicked) if c]
    tot = 0.0
    for assign in itertools.product((0, 1), repeat=len(idx)):  # 1 = A
        p = np.prod([q[i] if s else 1 - q[i] for i, s in zip(idx, assign)])
        tot += p * np.sign(sum(-1 if s else 1 for s in assign))
    return tot


# -------------------------------------------------------------------------------------------- user simulation
def draw_query(rng, sigma_a, sigma_b, click_sd=0.5):
    rel = rng.beta(0.6, 2.5, N_DOCS)
    a = list(np.argsort(-(rel + rng.normal(0, sigma_a, N_DOCS))))
    b = list(np.argsort(-(rel + rng.normal(0, sigma_b, N_DOCS))))
    clickiness = np.exp(rng.normal(0.3, click_sd))  # users and queries differ in how much they click
    return rel, [int(x) for x in a], [int(x) for x in b], clickiness


def clicks_on(page, rel, clickiness, rng, cont=CONTINUE):
    """Dependent click model. Returns (clicked flags, satisfied?)."""
    clicked = [False] * len(page)
    for i, d in enumerate(page):
        if rng.random() < min(1.0, clickiness * rel[d]):
            clicked[i] = True
            if rng.random() < rel[d]:
                return clicked, True
        if rng.random() > cont:
            break
    return clicked, False


def simulate(rng, n, sigma_a=1.0, sigma_b=0.6, methods=("tdi", "bi", "pi"), cont=CONTINUE, click_sd=0.5):
    """n impressions. For each: the A/B outcome under A and under B (independent users), and the outcome of
    each interleaving method on one interleaved page. Also the clicks each team got in TDI."""
    out = {k: np.zeros(n) for k in ("sat_A", "sat_B", "clk_A", "clk_B", "clicks_A", "clicks_B", *methods)}
    for j in range(n):
        # A/B: each arm sees its own users and queries (independent impressions)
        for arm in ("A", "B"):
            rel, a, b, c = draw_query(rng, sigma_a, sigma_b, click_sd)
            cl, sat = clicks_on((a if arm == "A" else b)[:K_SLOTS], rel, c, rng, cont)
            out["sat_" + arm][j], out["clk_" + arm][j] = sat, sum(cl)
        # interleaving: one query, one user, both rankers on the same page
        rel, a, b, c = draw_query(rng, sigma_a, sigma_b, click_sd)
        if "tdi" in methods:
            page, team = team_draft(a, b, K_SLOTS, rng)
            cl, _ = clicks_on(page, rel, c, rng, cont)
            out["tdi"][j] = tdi_outcome(team, cl)
            out["clicks_A"][j] = sum(x for x, t in zip(cl, team) if t == "A")
            out["clicks_B"][j] = sum(x for x, t in zip(cl, team) if t == "B")
        if "bi" in methods:
            page = balanced(a, b, K_SLOTS, rng.random() < 0.5)
            out["bi"][j] = balanced_outcome(page, a, b, clicks_on(page, rel, c, rng, cont)[0])
        if "pi" in methods:
            page, q = probabilistic(a, b, K_SLOTS, rng)
            out["pi"][j] = pi_outcome(q, clicks_on(page, rel, c, rng, cont)[0])
    return out


def n_needed_ab(p_a, p_b, alpha=0.05, power=0.8):
    """Total impressions (both arms) for a two-sided two-proportion z test, equal split."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return 2 * z ** 2 * (p_a * (1 - p_a) + p_b * (1 - p_b)) / (p_b - p_a) ** 2


def n_needed_interleaving(o, alpha=0.05, power=0.8):
    """Impressions for a two-sided one-sample t test that the mean outcome is 0."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return z ** 2 * o.var(ddof=1) / o.mean() ** 2


# ------------------------------------------------------------------------------------- bias under random clicks
def expected_outcome_random_clicks(a, b, k, method, p_click=0.3):
    """Exact expected outcome when every slot is clicked independently with prob p_click (clicks ignore the
    documents, so a fair method must give 0). Enumerates all coin sequences and click patterns."""
    tot = 0.0
    if method == "balanced":
        coin_sets = [(True,), (False,)]
    else:  # team draft: one coin per round
        coin_sets = list(itertools.product((True, False), repeat=(k + 1) // 2))
    for coins in coin_sets:
        if method == "balanced":
            page = balanced(a, b, k, coins[0]); team = None
        else:
            page, team = team_draft(a, b, k, None, coins=list(coins))
        for cl in itertools.product((False, True), repeat=len(page)):
            p = np.prod([p_click if c else 1 - p_click for c in cl])
            o = balanced_outcome(page, a, b, cl) if method == "balanced" else tdi_outcome(team, cl)
            tot += p * o / len(coin_sets)
    return tot


def demo():
    rng = np.random.default_rng(2024)

    print("1. Worked example (team draft): A = [1,2,3,4], B = [2,5,1,6], A picks first in both rounds")
    page, team = team_draft([1, 2, 3, 4], [2, 5, 1, 6], 4, rng, coins=[True, True])
    print("   page", page, "teams", team)
    cl = [d in (3, 5) for d in page]
    print("   clicks on docs 3 and 5 ->", {1: "B wins", -1: "A wins", 0: "tie"}[tdi_outcome(team, cl)])
    page, team = team_draft([1, 2, 3, 4], [2, 5, 1, 6], 4, rng, coins=[True, False])
    print("   coin says B first in round 2: page", page, "teams", team)

    print("\n2. Bias under random clicks (every slot clicked with prob 0.3, whatever the document)")
    a, b = [0, 1, 2, 3], [1, 2, 3, 0]
    print(f"   A = {a}, B = {b} (B = A with the top doc moved to the bottom)")
    print(f"   balanced : E[outcome] = {expected_outcome_random_clicks(a, b, 4, 'balanced'):+.3f}  (biased)")
    print(f"   team draft: E[outcome] = {expected_outcome_random_clicks(a, b, 4, 'tdi'):+.3f}  (fair)")

    print("\n3. Interleaving vs A/B: impressions for 80% power (alpha = 0.05), 20,000 simulated impressions")
    print("   ranker A: sigma = 1.0, ranker B: sigma = 0.6 (B is better)")
    s = simulate(rng, 20_000)
    pa, pb = s["sat_A"].mean(), s["sat_B"].mean()
    n_ab = n_needed_ab(pa, pb)
    print(f"   A/B   satisfied rate A = {pa:.3f}, B = {pb:.3f}, lift = {pb - pa:+.4f}  -> {n_ab:,.0f} impressions")
    for m in ("tdi", "bi", "pi"):
        o = s[m]
        nn = n_needed_interleaving(o)
        ties = np.mean(np.abs(o) < 1e-12)
        print(f"   {m.upper():4s}  mean outcome = {o.mean():+.4f}, SD = {o.std():.3f}, ties = {ties:.0%}"
              f"  -> {nn:,.0f} impressions ({n_ab / nn:.1f}x fewer)")
    o = s["tdi"]
    nz = o[o != 0]
    print(f"   TDI sign test on the {len(nz):,} non-tied impressions: B wins {np.mean(nz > 0):.1%},"
          f" p = {stats.binomtest(int((nz > 0).sum()), len(nz)).pvalue:.1e}")

    print("\n4. Where the gain comes from: the same comparison for users who scroll further (TDI)")
    print(f"   {'P(continue)':>11s} {'A/B lift':>9s} {'A/B n':>8s} {'TDI mean':>9s} {'TDI n':>7s} {'ratio':>6s}")
    for cont in (0.70, 0.85, 0.95):
        r = simulate(rng, 12_000, methods=("tdi",), cont=cont)
        pa, pb = r["sat_A"].mean(), r["sat_B"].mean()
        na, ni = n_needed_ab(pa, pb), n_needed_interleaving(r["tdi"])
        print(f"   {cont:11.2f} {pb - pa:+9.4f} {na:8,.0f} {r['tdi'].mean():+9.4f} {ni:7,.0f} {na / ni:5.1f}x")

    print("\n5. The variance of the difference inside one interleaved impression (TDI clicks per team)")
    print(f"   {'click SD':>8s} {'Var A':>6s} {'Var B':>6s} {'Cov':>7s} {'corr':>6s} {'Var(B-A)':>9s} {'if indep.':>9s}")
    for sd in (0.0, 0.5, 1.0):
        r = simulate(rng, 12_000, methods=("tdi",), click_sd=sd)
        c = np.cov(r["clicks_A"], r["clicks_B"])
        print(f"   {sd:8.1f} {c[0, 0]:6.3f} {c[1, 1]:6.3f} {c[0, 1]:+7.3f} "
              f"{np.corrcoef(r['clicks_A'], r['clicks_B'])[0, 1]:+6.2f} {c[0, 0] + c[1, 1] - 2 * c[0, 1]:9.3f}"
              f" {c[0, 0] + c[1, 1]:9.3f}")

    print("\n6. Does interleaving agree with A/B on the direction? (TDI, 6,000 impressions each)")
    for sa, sb in ((1.0, 1.0), (1.0, 0.8), (0.8, 1.0), (0.6, 1.0)):
        r = simulate(rng, 6000, sa, sb, methods=("tdi",))
        print(f"   sigma_A = {sa}, sigma_B = {sb}: A/B lift (B - A) = {r['sat_B'].mean() - r['sat_A'].mean():+.3f}"
              f" (SE {np.sqrt(r['sat_A'].var() / 6000 + r['sat_B'].var() / 6000):.3f});"
              f" TDI mean = {r['tdi'].mean():+.3f} (SE {r['tdi'].std() / np.sqrt(6000):.3f})")


if __name__ == "__main__":
    demo()
