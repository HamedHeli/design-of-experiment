"""Interference: when treating one user changes another user's outcome. Not in the STAT 404 notes.

SUTVA and the estimand
    Every design in folders 00-13 assumes Y_i depends only on unit i's own treatment (no interference,
    part of SUTVA). The quantity a launch decision needs is the GLOBAL treatment effect
        GTE = E[Y | everyone treated] - E[Y | nobody treated].
    With interference, the A/B difference E[Y | W_i = 1] - E[Y | W_i = 0] under a 50/50 split estimates
    something else, and the bias can have either sign.

Two mechanisms simulated here
    1. Competition for a shared, limited resource (negative spillover): a marketplace where each city has a
       fixed supply. A treatment that makes users book more takes bookings away from control users in the
       same city, so control looks worse than "nobody treated" and the A/B lift OVERSTATES the GTE.
       Same story: ads auctions with budgets, creators competing for a fixed amount of viewer attention.
    2. Network spillover (positive): a sharing feature helps the user who gets it AND their friends. With
       user-level randomization treated and control users have the same share of treated friends, so the
       spillover cancels and the A/B lift UNDERSTATES the GTE.

The design fix: randomize clusters
    Randomize whole cities (or friend communities, or time windows: switchbacks) so that interference
    happens mostly inside a cluster that is entirely treated or entirely control. The estimate is (nearly)
    unbiased for the GTE, at the price of a much larger SE: the effective sample size is the number of
    clusters (the design effect of folder 11's split plot and folder 12's cluster-robust SEs).

Run:  python 14-online-ab-testing/04-interference/interference.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def cluster_means_test(y, w, cluster):
    """Difference in arm means of cluster-mean outcomes (clusters are the units) and its Welch SE."""
    k = cluster.max() + 1
    m = np.bincount(cluster, y, k) / np.bincount(cluster, minlength=k)
    wc = np.bincount(cluster, w, k) / np.bincount(cluster, minlength=k)
    a, b = m[wc == 1], m[wc == 0]
    return a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


def user_test(y, w):
    a, b = y[w == 1], y[w == 0]
    return a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


# --- 1. marketplace with fixed supply ----------------------------------------------------------------
def marketplace(rng, w, city, demand, supply, lift=0.2):
    """Bookings per user. City c fills supply_c * (1 - exp(-D_c / supply_c)) bookings (saturating in total
    demand D_c), shared among its users in proportion to their (treated-boosted) demand."""
    d = demand * (1 + lift * w)
    D = np.bincount(city, d)
    filled = supply * (1 - np.exp(-D / supply))
    return rng.poisson(d / D[city] * filled[city]).astype(float)


def market_world(rng, n_cities=200, users_per_city=500):
    city = np.repeat(np.arange(n_cities), users_per_city)
    demand = rng.gamma(2.0, 0.5, size=city.size) * rng.lognormal(0, 0.3, n_cities)[city]
    supply = np.bincount(city, demand) * 0.8           # supply covers 80% of baseline demand: tight market
    return city, demand, supply


def market_gte(city, demand, supply, rng):
    n = city.size
    y1 = marketplace(rng, np.ones(n), city, demand, supply)
    y0 = marketplace(rng, np.zeros(n), city, demand, supply)
    return y1.mean() - y0.mean()


# --- 2. network spillover ---------------------------------------------------------------------------
def network_world(rng, n_comm=400, size=50, p_in=0.2, p_out_edges=1.0):
    """Users in communities; each user has ~p_in*size friends inside the community and ~p_out_edges outside.
    Returns community labels and a sparse friend list as (i, j) edges."""
    comm = np.repeat(np.arange(n_comm), size)
    n = comm.size
    ii, jj = [], []
    for c in range(n_comm):
        idx = np.arange(c * size, (c + 1) * size)
        a = rng.random((size, size)) < p_in
        a = np.triu(a, 1)
        r, s = np.nonzero(a)
        ii.append(idx[r]), jj.append(idx[s])
    m = int(p_out_edges * n / 2)
    ii.append(rng.integers(n, size=m)), jj.append(rng.integers(n, size=m))
    i, j = np.concatenate(ii), np.concatenate(jj)
    keep = i != j
    return comm, np.concatenate([i[keep], j[keep]]), np.concatenate([j[keep], i[keep]])


def network_outcome(rng, w, src, dst, tau=0.10, gamma=0.20):
    """Y_i = 1 + tau W_i + gamma * (share of i's friends treated) + noise."""
    n = w.size
    deg = np.bincount(src, minlength=n)
    treated_friends = np.bincount(src, w[dst], minlength=n)
    share = np.where(deg > 0, treated_friends / np.maximum(deg, 1), 0.0)
    return 1 + tau * w + gamma * share + rng.normal(0, 1, n)


def demo():
    rng = np.random.default_rng(144)

    city, demand, supply = market_world(rng)
    gte = market_gte(city, demand, supply, rng)
    print(f"1. marketplace, 200 cities x 500 users, tight supply; treatment raises each user's demand 20%")
    print(f"   global effect (everyone vs nobody treated): {gte:+.4f} bookings per user "
          f"({gte / marketplace(rng, np.zeros(city.size), city, demand, supply).mean():+.1%})")
    w = (rng.random(city.size) < 0.5).astype(float)
    y = marketplace(rng, w, city, demand, supply)
    d, se = user_test(y, w)
    print(f"   user-randomized 50/50:  {d:+.4f} (SE {se:.4f})   bias {d - gte:+.4f}  ({d / gte:.1f}x the GTE)")
    wc = (rng.random(200) < 0.5).astype(float)[city]
    y = marketplace(rng, wc, city, demand, supply)
    d, se = cluster_means_test(y, wc, city)
    print(f"   city-randomized 50/50:  {d:+.4f} (SE {se:.4f})   bias {d - gte:+.4f}")

    comm, src, dst = network_world(rng)
    n = comm.size
    gte_net = 0.10 + 0.20
    print(f"\n2. network spillover, {n:,} users in 400 communities of 50; tau = 0.10 own effect, "
          f"gamma = 0.20 from treated friends; GTE = {gte_net:.2f}")
    deg = np.bincount(src, minlength=n)
    inside = np.bincount(src, comm[src] == comm[dst], minlength=n)
    print(f"   {inside.sum() / deg.sum():.0%} of friendships are inside a community")
    reps = 200
    res = {"user": [], "community": []}
    for _ in range(reps):
        w = (rng.random(n) < 0.5).astype(float)
        res["user"].append(user_test(network_outcome(rng, w, src, dst), w))
        wc = (rng.random(400) < 0.5).astype(float)[comm]
        res["community"].append(cluster_means_test(network_outcome(rng, wc, src, dst), wc, comm))
    for k, v in res.items():
        v = np.array(v)
        cover = (np.abs(v[:, 0] - gte_net) < 1.96 * v[:, 1]).mean()
        print(f"   {k + '-randomized':<22}: mean estimate {v[:, 0].mean():.3f}, sd {v[:, 0].std():.4f}, "
              f"mean SE {v[:, 1].mean():.4f}, CI covers GTE {cover:.2f}")


if __name__ == "__main__":
    demo()
