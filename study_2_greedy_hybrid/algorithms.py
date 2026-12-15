"""Study 2: Conventional Greedy, Lazy Greedy and hybrid Lazy Greedy + Local
Search (LG-LS) for weighted maximum coverage.

Shared instance convention (project plan, section 14):

    A : bool array, shape (m, n). A[j, i] is True if facility j covers centre i.
    W : nonnegative int array, shape (n,). Population weights.
    k : int, 0 <= k <= m. Facility budget. Facility indices are zero-based.

Objective f(S): total weight of the centres covered by at least one facility
in S. Each centre is counted once, however many facilities cover it.

Design decisions that the tests rely on:

* One marginal-gain evaluator (``_GainEvaluator``) is used by both greedy
  methods, and every call to it counts as one marginal-gain evaluation. Both
  methods count the m gains of the first round, so the counts are directly
  comparable.
* Ties are broken towards the lowest facility index. With this rule Lazy
  Greedy selects exactly the same facilities, in the same order, as
  Conventional Greedy.
* Both greedy methods stop early when the best marginal gain is 0. At that
  point no uncovered centre with positive weight can be reached by any
  facility, so adding facilities cannot change the objective and the
  solution is already optimal. They may therefore return fewer than k
  facilities; "at most k" is all the problem requires.
* Local search accepts only strictly improving single swaps and takes the
  best one per iteration (ties: lowest removed facility p, then lowest added
  facility q). It keeps a per-centre coverage count, so a swap is scored in
  O(n) without recomputing the whole solution.

This file only imports NumPy and the standard library, so the integrated
benchmark can load it next to the other studies' modules.
"""

from __future__ import annotations

import heapq
import itertools
import math

import numpy as np


# ---------------------------------------------------------------------------
# Input handling and the shared objective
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
    """Weight of the centres covered by at least one selected facility."""
    A = np.asarray(A, dtype=bool)
    W = np.asarray(W, dtype=np.int64)
    sel = np.asarray(list(selected), dtype=np.int64)
    if sel.size == 0 or A.shape[1] == 0:
        return 0
    return int(W[A[sel].any(axis=0)].sum())


class _GainEvaluator:
    """Marginal gains with respect to the current set of covered centres.

    ``gain(j)`` is the total weight of centres that facility j covers and
    that are not yet covered. Every call is counted in ``evaluations``.
    """

    def __init__(self, A, W):
        self.AW = A.astype(np.int64) * W          # weighted coverage rows
        self.uncovered = np.ones(A.shape[1], dtype=np.int64)
        self.A = A
        self.evaluations = 0

    def gain(self, j: int) -> int:
        self.evaluations += 1
        return int(self.AW[j] @ self.uncovered)

    def add(self, j: int) -> None:
        self.uncovered[self.A[j]] = 0


# ---------------------------------------------------------------------------
# Conventional Greedy
# ---------------------------------------------------------------------------

def greedy(A, W, k) -> dict:
    """Conventional Greedy.

    In each round, compute the marginal gain of every unselected facility and
    select the largest (ties: lowest index). Stops after k rounds or when the
    best gain is 0.

    Returns a dict with ``selected`` (in selection order), ``objective``,
    ``marginal_evaluations`` and ``gains`` (the gain of each selection).
    """
    A, W, k = _prepare(A, W, k)
    m = A.shape[0]
    ev = _GainEvaluator(A, W)
    in_set = np.zeros(m, dtype=bool)
    selected, gains = [], []

    for _ in range(k):
        best, best_gain = -1, -1
        for j in range(m):
            if in_set[j]:
                continue
            g = ev.gain(j)
            if g > best_gain:              # strict: keeps the lowest index
                best, best_gain = j, g
        if best_gain <= 0:
            break
        in_set[best] = True
        ev.add(best)
        selected.append(best)
        gains.append(best_gain)

    return {"selected": selected, "objective": int(sum(gains)),
            "marginal_evaluations": ev.evaluations, "gains": gains}


# ---------------------------------------------------------------------------
# Lazy Greedy
# ---------------------------------------------------------------------------

def lazy_greedy(A, W, k) -> dict:
    """Lazy Greedy (accelerated greedy) with a max-priority queue.

    The heap holds (-bound, j), where bound is the gain of facility j when it
    was last computed. Adding facilities never uncovers a centre, so a gain
    can only shrink over time and an old value is an upper bound on the
    current one. In each round the top entry is recomputed if it is stale;
    once the top entry is fresh (computed in this round), it is at least as
    large as every other entry's upper bound and is selected.

    Because heap keys compare (-gain, index), a fresh top entry is the
    facility with the largest current gain and, among equal gains, the lowest
    index: exactly Conventional Greedy's choice.

    Returns the same keys as ``greedy``.
    """
    A, W, k = _prepare(A, W, k)
    m = A.shape[0]
    ev = _GainEvaluator(A, W)
    selected, gains = [], []
    if k == 0:
        return {"selected": selected, "objective": 0,
                "marginal_evaluations": 0, "gains": gains}

    heap = [(-ev.gain(j), j) for j in range(m)]
    heapq.heapify(heap)
    fresh_round = [0] * m          # round in which each bound was computed

    for r in range(k):
        while heap and fresh_round[heap[0][1]] != r:
            _, j = heapq.heappop(heap)
            fresh_round[j] = r
            heapq.heappush(heap, (-ev.gain(j), j))
        if not heap:
            break
        neg_gain, j = heap[0]
        if -neg_gain <= 0:
            break
        heapq.heappop(heap)
        ev.add(j)
        selected.append(j)
        gains.append(-neg_gain)

    return {"selected": selected, "objective": int(sum(gains)),
            "marginal_evaluations": ev.evaluations, "gains": gains}


# ---------------------------------------------------------------------------
# Local search with maintained coverage counts
# ---------------------------------------------------------------------------

def swap_delta(A, W, cnt, p, q) -> int:
    """Change in the objective from replacing selected p by unselected q.

    ``cnt[i]`` is the number of selected facilities that cover centre i.
    Removing p loses the centres that only p covers (cnt == 1 and p covers
    them). Adding q then gains the centres it covers that would be
    uncovered: cnt == 0, or covered only by p. O(n).
    """
    only_p = A[p] & (cnt == 1)
    loss = int(W[only_p].sum())
    gain = int(W[A[q] & ((cnt == 0) | only_p)].sum())
    return gain - loss


def local_search(A, W, k, initial, max_swaps: int = 10) -> dict:
    """Best-improvement single-swap local search from ``initial``.

    Each iteration scores every swap (p in S, q not in S) and applies the
    best one if it strictly increases the objective (ties: lowest p, then
    lowest q). Stops when no swap improves or after ``max_swaps`` accepted
    swaps. The objective never decreases, so the result is at least as good
    as ``initial``.

    For one removed facility p, all candidate gains are computed at once as
    one matrix-vector product over the unselected rows; each (p, q) pair
    still costs O(n), so one iteration is O(k (m - k) n).

    Returns ``selected`` (sorted), ``objective``, ``initial_objective``,
    ``swaps`` (list of (p, q, delta)), ``swap_evaluations`` (number of
    (p, q) pairs scored), ``trace`` (objective after 0, 1, 2, ... swaps) and
    ``hit_swap_cap`` (True if the search stopped at ``max_swaps`` rather
    than at a local optimum).
    """
    A, W, k = _prepare(A, W, k)
    m = A.shape[0]
    S = sorted(int(j) for j in initial)
    if len(set(S)) != len(S) or len(S) > k:
        raise ValueError("initial solution must have at most k distinct "
                         "facilities")
    in_set = np.zeros(m, dtype=bool)
    in_set[S] = True
    cnt = A[S].sum(axis=0).astype(np.int64) if S else \
        np.zeros(A.shape[1], dtype=np.int64)
    objective = int(W[cnt > 0].sum())
    initial_objective = objective
    trace, swaps = [objective], []
    swap_evaluations = 0
    hit_cap = False

    while True:
        unsel = np.flatnonzero(~in_set)
        if not S or unsel.size == 0:
            break
        if len(swaps) >= max_swaps:
            hit_cap = True
            break
        A_unsel = A[unsel].astype(np.int64)
        zero, once = cnt == 0, cnt == 1
        best_delta, best = 0, None
        for p in S:                                   # ascending p
            only_p = A[p] & once
            loss = int(W[only_p].sum())
            target = (zero | only_p).astype(np.int64) * W
            deltas = A_unsel @ target - loss
            swap_evaluations += unsel.size
            idx = int(np.argmax(deltas))              # first max: lowest q
            if deltas[idx] > best_delta:              # strict improvement
                best_delta, best = int(deltas[idx]), (p, int(unsel[idx]))
        if best is None:
            break
        p, q = best
        cnt -= A[p]
        cnt += A[q]
        in_set[p], in_set[q] = False, True
        S = sorted(set(S) - {p} | {q})
        objective += best_delta
        swaps.append((p, q, best_delta))
        trace.append(objective)

    return {"selected": S, "objective": objective,
            "initial_objective": initial_objective, "swaps": swaps,
            "swap_evaluations": swap_evaluations, "trace": trace,
            "hit_swap_cap": hit_cap}


def lg_ls(A, W, k, max_swaps: int = 10) -> dict:
    """Hybrid LG-LS: Lazy Greedy, then local search from its solution.

    ``marginal_evaluations`` counts only the Lazy Greedy phase (so it is
    comparable with the greedy methods); the local-search work is reported
    separately as ``swap_evaluations``.
    """
    lazy = lazy_greedy(A, W, k)
    ls = local_search(A, W, k, lazy["selected"], max_swaps=max_swaps)
    ls["lazy_selected"] = lazy["selected"]
    ls["marginal_evaluations"] = lazy["marginal_evaluations"]
    return ls


# ---------------------------------------------------------------------------
# Independent reference optimum (validation only, small instances)
# ---------------------------------------------------------------------------

def brute_force_optimum(A, W, k, max_combinations: int = 5_000_000) -> dict:
    """Exact optimum by trying every set of min(k, m) facilities.

    Used only to validate the approximate methods on small instances; it is
    deliberately independent of Member 1's recursive exhaustive search.
    Adding a facility never lowers the objective, so checking sets of size
    exactly min(k, m) is enough. Ties: the lexicographically first set.
    """
    A, W, k = _prepare(A, W, k)
    m = A.shape[0]
    combos = math.comb(m, k)
    if combos > max_combinations:
        raise ValueError(f"C({m}, {k}) = {combos} exceeds max_combinations")
    best, best_set = -1, ()
    for combo in itertools.combinations(range(m), k):
        value = int(W[A[list(combo)].any(axis=0)].sum()) if combo else 0
        if value > best:
            best, best_set = value, combo
    return {"selected": list(best_set), "objective": max(best, 0),
            "combinations": combos}


# ---------------------------------------------------------------------------
# Integration wrappers for comparative_evaluation/benchmark.py
# ---------------------------------------------------------------------------

def _wrap(result, **extra) -> dict:
    out = {"selected": [int(j) for j in result["selected"]],
           "objective": int(result["objective"]),
           "status": "ok", "upper_bound": None,
           "marginal_evaluations": int(result["marginal_evaluations"])}
    out.update(extra)
    return out


def solve_greedy(A, W, k) -> dict:
    """Conventional Greedy in the shared solve(A, W, k) format."""
    return _wrap(greedy(A, W, k))


def solve_lazy_greedy(A, W, k) -> dict:
    """Lazy Greedy in the shared solve(A, W, k) format."""
    return _wrap(lazy_greedy(A, W, k))


def solve_lg_ls(A, W, k, max_swaps: int = 10) -> dict:
    """Hybrid LG-LS in the shared solve(A, W, k) format.

    ``marginal_evaluations`` is the Lazy Greedy phase only; the extra keys
    describe the local-search phase.
    """
    r = lg_ls(A, W, k, max_swaps=max_swaps)
    return _wrap(r, initial_objective=r["initial_objective"],
                 swaps_accepted=len(r["swaps"]),
                 swap_evaluations=r["swap_evaluations"])
