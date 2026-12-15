"""Study 1: Dijkstra, coverage-matrix construction and recursive exhaustive
search for weighted maximum coverage.

Pipeline:

    city graph --Dijkstra--> travel times D --threshold T--> coverage matrix A
                                                         --exhaustive--> optimum

Shared instance convention (project plan, section 14):

    A : bool array, shape (m, n). A[j, i] is True if facility j covers
        centre i, i.e. the travel time from facility j to centre i is <= T.
    W : nonnegative int array, shape (n,). Population weights.
    k : int, 0 <= k <= m. Facility budget. Indices are zero-based.

Objective f(S): total population of the centres covered by AT LEAST ONE
facility in S. A centre covered twice is still counted once.

This file imports only NumPy and the standard library, so the integrated
benchmark (comparative_evaluation/benchmark.py) can load it next to the
other studies' modules.
"""

from __future__ import annotations

import heapq
import math

import numpy as np


# ---------------------------------------------------------------------------
# 1. Dijkstra's algorithm (binary heap)
# ---------------------------------------------------------------------------

def dijkstra(adj, source: int) -> np.ndarray:
    """Shortest travel time from ``source`` to every node.

    ``adj[u]`` is a list of (v, w) pairs with w > 0.
    Returns a float array ``dist``; dist[v] = inf if v cannot be reached
    (that is how disconnected road networks are handled).

    Idea: grow a "settled" region outward from the source, always settling
    the closest node that is not settled yet. The heap gives us that node
    in O(log V).

    Why it is correct: when node u comes off the heap with distance d, every
    other route to u must leave the settled region through some node that is
    still on the heap with distance >= d, and road times are positive, so
    that route cannot be shorter than d. So d is final.

    The heap may contain old, larger entries for a node ("lazy deletion");
    we simply skip them when they come off. Each road can push at most one
    entry, so the heap holds O(E) entries and the total cost is
    O((V + E) log V).
    """
    V = len(adj)
    dist = np.full(V, math.inf)
    dist[source] = 0.0
    settled = np.zeros(V, dtype=bool)
    heap = [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if settled[u]:            # an old, outdated entry: skip it
            continue
        settled[u] = True
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:      # found a faster route to v
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist


def candidate_distances(adj, candidates) -> np.ndarray:
    """Run Dijkstra once from every candidate facility.

    Returns D with shape (m, V): D[j, i] = travel time from the j-th
    candidate to node i. Roads are undirected, so this is also the time
    from node i to that facility.
    Cost: m runs of Dijkstra, O(m (V + E) log V).
    """
    return np.vstack([dijkstra(adj, int(c)) for c in candidates])


# ---------------------------------------------------------------------------
# 2. Coverage matrix
# ---------------------------------------------------------------------------

def threshold_from_percentile(D: np.ndarray, q: float = 15.0) -> float:
    """Pick the response time T as the q-th percentile of all finite
    facility-to-centre travel times.

    A fixed T would make big cities trivially easy or small cities
    impossible. Using a percentile keeps the problem comparably hard across
    sizes: each facility reaches roughly q% of the reachable centres.
    """
    finite = D[np.isfinite(D)]
    if finite.size == 0:
        return 0.0
    return float(np.percentile(finite, q))


def coverage_matrix(D: np.ndarray, T: float) -> np.ndarray:
    """A[j, i] = True if centre i is reachable from facility j within T.

    inf <= T is False, so unreachable centres are never covered. O(mn).
    """
    return np.asarray(D) <= T


def build_instance(city: dict, k: int, q: float = 15.0):
    """City -> (A, W, k, T, D): the full preprocessing step of the plan."""
    D = candidate_distances(city["adj"], city["candidates"])
    T = threshold_from_percentile(D, q)
    return coverage_matrix(D, T), city["W"].copy(), int(k), T, D


# ---------------------------------------------------------------------------
# 3. Objective
# ---------------------------------------------------------------------------

def _prepare(A, W, k):
    """Validate and normalise an instance. Returns (A, W, k_eff)."""
    A = np.asarray(A, dtype=bool)
    W = np.asarray(W, dtype=np.int64)
    if A.ndim != 2:
        raise ValueError("A must be a 2-D array of shape (m, n)")
    m, n = A.shape
    if W.shape != (n,):
        raise ValueError(f"W must have shape ({n},), got {W.shape}")
    if np.any(W < 0):
        raise ValueError("population weights must be nonnegative")
    k = int(k)
    if k < 0:
        raise ValueError("budget k must be nonnegative")
    return A, W, min(k, m)


def evaluate(A, W, selected) -> int:
    """Population covered by at least one selected facility (no double
    counting: ``any`` over the selected rows marks each centre once)."""
    A = np.asarray(A, dtype=bool)
    W = np.asarray(W, dtype=np.int64)
    sel = np.asarray(list(selected), dtype=np.int64)
    if sel.size == 0 or A.shape[1] == 0:
        return 0
    return int(W[A[sel].any(axis=0)].sum())


# ---------------------------------------------------------------------------
# 4. Recursive exhaustive search
# ---------------------------------------------------------------------------

def exhaustive_search(A, W, k) -> dict:
    """Exact optimum by recursively enumerating every set of k facilities.

    For facility j = 0, 1, ..., m-1 the recursion branches twice:
    "take j" or "skip j". A branch stops when it has k facilities (a full
    set, which is scored) or when too few facilities are left to reach k
    (pruned: it could never become a full set).

    Why only sets of size exactly k?  Adding a facility never uncovers a
    centre, so the objective never goes down. Some best set therefore has
    exactly k facilities (when k <= m).

    Counting: let C(m, k) be the number of full sets visited. Taking j
    leaves C(m-1, k-1) ways, skipping j leaves C(m-1, k), so
        C(m, k) = C(m-1, k-1) + C(m-1, k)        (Pascal's rule)
    which is exactly the binomial coefficient. Each full set is scored in
    O(n), and adding/removing a facility on the way costs O(n), so the
    total time is O(C(m, k) * k * n). Extra space: O(n) for the counts plus
    O(m) recursion depth.

    The search keeps ``cnt[i]`` = number of chosen facilities covering
    centre i. Taking j adds row j; backtracking subtracts it again.

    Ties: the first full set found wins. "Take" is explored before "skip",
    so sets are visited in lexicographic order and the lexicographically
    smallest best set is returned.

    Returns ``selected`` (sorted), ``objective``, ``combinations``
    (full sets scored, = C(m, k)) and ``nodes`` (recursive calls made).
    """
    A, W, k = _prepare(A, W, k)
    m, n = A.shape
    rows = A.astype(np.int64)
    cnt = np.zeros(n, dtype=np.int64)
    chosen: list[int] = []
    best = {"objective": -1, "selected": []}
    stats = {"combinations": 0, "nodes": 0}

    def search(j: int) -> None:
        stats["nodes"] += 1
        if len(chosen) == k:                     # a full set: score it
            stats["combinations"] += 1
            value = int(W[cnt > 0].sum())
            if value > best["objective"]:        # strict: first set wins ties
                best["objective"] = value
                best["selected"] = list(chosen)
            return
        if m - j < k - len(chosen):              # cannot reach k: prune
            return
        # Branch 1: take facility j.
        # (cnt[:] updates the array in place. Writing "cnt += ..." inside
        # this nested function would make Python treat cnt as a new local
        # variable and raise UnboundLocalError.)
        chosen.append(j)
        cnt[:] += rows[j]
        search(j + 1)
        cnt[:] -= rows[j]                        # undo (backtrack)
        chosen.pop()
        # Branch 2: skip facility j.
        search(j + 1)

    search(0)
    return {"selected": best["selected"], "objective": max(best["objective"], 0),
            "combinations": stats["combinations"], "nodes": stats["nodes"]}


# ---------------------------------------------------------------------------
# 5. Integration wrapper for comparative_evaluation/benchmark.py
# ---------------------------------------------------------------------------

def solve_exhaustive(A, W, k) -> dict:
    """Exhaustive search in the shared solve(A, W, k) format.

    The benchmark itself skips instances where C(m, k) is too large, so no
    size limit is applied here.
    """
    r = exhaustive_search(A, W, k)
    return {"selected": [int(j) for j in r["selected"]],
            "objective": int(r["objective"]),
            "status": "optimal",
            "upper_bound": None,
            "marginal_evaluations": None,
            "combinations": int(r["combinations"])}
