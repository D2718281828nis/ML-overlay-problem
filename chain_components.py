"""Connected components of a k-NN graph with a link filter (no labels used).

The plain method (link every point to its k nearest neighbours, score a point by the size of
its component) fails when chains lie among random points: every random point must have k links,
so random points merge into components larger than the chains. The filter works in three steps:

1. ``chain_step``: find the distance at which point pairs are unusually frequent.
2. Keep only k-NN links of that length, and join each link only to its straightest continuation.
3. Score each point by the size of its chain.

Which group is red? The graph cannot know colour names, so one assumption is used: red is the
minority. If loose points (in chains of fewer than 6 points) make up 3-50% of the data, the
majority forms the chains and red = the loose points; otherwise red = the longest chains.

It needs evenly spaced chains. If no step is found, the plain graph is used.
Same algorithm as "Graph: connected components" in docs/index.html.

Check it on any CSV with X, Y, Color columns:
    python chain_components.py df_red_green_chains.csv
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors

STEP_TOL = 1.5     # px: allowed deviation of a link from the chain step
MAX_TURN = 100.0   # degrees: sharpest turn that still continues a chain
LOOSE_SIZE = 6     # a point in a chain of fewer points is loose
LOOSE_MIN = 0.03   # smaller shares of loose points are treated as broken chain ends
MIN_Z = 6.0        # excess of pairs (in standard deviations) needed to accept a step


def chain_step(P):
    """Regular distance between consecutive chain points (px), or None if there is none."""
    P = np.asarray(P, float)
    pairs = cKDTree(P).query_pairs(45, output_type="ndarray")
    d = np.linalg.norm(P[pairs[:, 0]] - P[pairs[:, 1]], axis=1)
    hist = np.histogram(d[d < 45], bins=np.arange(0, 45.5, .5))[0]
    count = lambda a, b: hist[int(round(a * 2)):int(round(b * 2))].sum()
    density = lambda a, b: count(a, b) / (b * b - a * a)
    radii = np.arange(6, 35, .5)
    z, edge = np.zeros(len(radii)), np.zeros(len(radii), bool)
    for i, r in enumerate(radii):
        left, right = density(r - 5, r - 2), density(r + 2, r + 5)
        expected = max(left, right) * ((r + 1) ** 2 - (r - 1) ** 2)
        n = count(r - 1, r + 1)
        z[i] = (n - expected) / np.sqrt(expected + 1)
        edge[i] = left < right / 2 and n < 5 * expected   # points only keep a minimum distance: not a step
    q = int(np.argmax(z >= z.max() / 2))                  # first strong peak; later ones are multiples of the step
    while q + 1 < len(z) and z[q + 1] > z[q]:
        q += 1
    return float(radii[q]) if z[q] >= MIN_Z and not edge[q] else None


def chain_components(P, k=4, link_filter=True):
    """Return (score, step, n_components, loose_is_red). Larger score = more likely red.
    `step` is None when the plain k-NN graph was used."""
    P = np.asarray(P, float)
    n = len(P)
    Z = (P - P.mean(0)) / P.std(0)
    dist, idx = NearestNeighbors(n_neighbors=k).fit(Z).kneighbors()   # no argument: a point is not its own neighbour
    tie = 1e-6 * dist[:, 0]                                           # ties: the denser point first
    links = np.unique(np.sort(np.c_[np.repeat(np.arange(n), k), idx.ravel()], axis=1), axis=0)

    step = chain_step(P) if link_filter else None
    if step is None:
        A = sparse.coo_matrix((np.ones(len(links)), links.T), shape=(n, n))
        nc, lab = connected_components(A, directed=False)
        return np.bincount(lab)[lab] - tie, None, nc, False

    length = np.linalg.norm(P[links[:, 0]] - P[links[:, 1]], axis=1)
    links = links[np.abs(length - step) <= STEP_TOL]
    incident = [[] for _ in range(n)]
    for e, (a, b) in enumerate(links):
        incident[a].append((e, b))
        incident[b].append((e, a))
    joins = []
    for p, inc in enumerate(incident):
        if len(inc) < 2:
            continue
        u = P[[j for _, j in inc]] - P[p]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        straight = -u @ u.T                                           # cos of the turn: 1 = straight on
        np.fill_diagonal(straight, -np.inf)
        best = straight.argmax(1)
        for a, b in enumerate(best):                                  # both links must prefer each other
            if a < b and best[b] == a and straight[a, b] > np.cos(np.radians(MAX_TURN)):
                joins.append((inc[a][0], inc[b][0]))
    m = len(links)
    joins = np.array(joins, int).reshape(-1, 2)
    nc, lab = connected_components(sparse.coo_matrix((np.ones(len(joins)), joins.T), shape=(m, m)), directed=False)
    members = np.unique(np.c_[np.repeat(lab, 2), links.ravel()], axis=0)   # (chain, point)
    chain_size = np.bincount(members[:, 0], minlength=nc)
    size = np.ones(n)
    np.maximum.at(size, members[:, 1], chain_size[members[:, 0]])
    loose = (size < LOOSE_SIZE).mean()
    loose_is_red = bool(LOOSE_MIN <= loose < .5)
    return (tie - size if loose_is_red else size - tie), step, nc, loose_is_red


if __name__ == "__main__":
    import sys

    import pandas as pd

    for name in sys.argv[1:] or ["df_red_green_chains.csv"]:
        df = pd.read_csv(name)
        red = df["Color"].str.contains("red").to_numpy()
        print(name)
        for link_filter in (False, True):
            for k in (2, 3, 4):
                score, step, nc, loose_is_red = chain_components(df[["X", "Y"]], k, link_filter)
                top = np.argsort(-score, kind="stable")[:red.sum()]
                print(f"  filter {'on ' if link_filter else 'off'} k={k}  F1 {red[top].mean():.3f}  "
                      f"step {step}  components {nc}  red = {'loose points' if loose_is_red else 'largest components'}")
