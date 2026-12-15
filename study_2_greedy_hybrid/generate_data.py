"""Synthetic coverage instances for Study 2 (Greedy, Lazy Greedy, LG-LS).

Every instance follows the shared convention from the project plan:

    A : bool array, shape (m, n). A[j, i] is True if facility j covers centre i.
    W : int array, shape (n,). Nonnegative population weights.
    k : int, 0 <= k <= m. Facility budget.

These are abstract coverage instances generated directly as matrices, not
models of real geography (graph-derived instances come from Member 1). Each
generator takes an explicit seed and returns a ``meta`` dict with every
parameter needed to regenerate the instance.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _check(m: int, n: int, k: int) -> None:
    if m < 0 or n < 0:
        raise ValueError("m and n must be nonnegative")
    if not 0 <= k <= m:
        raise ValueError(f"budget k={k} must satisfy 0 <= k <= m={m}")


def population_weights(n: int, rng: np.random.Generator,
                       low: int = 1, high: int = 2000) -> np.ndarray:
    """Positive integer weights with a right-skewed (lognormal) shape:
    a few large centres and many small ones, clipped to [low, high]."""
    raw = rng.lognormal(mean=np.log(80), sigma=1.0, size=n)
    return np.clip(np.rint(raw), low, high).astype(np.int64)


# ---------------------------------------------------------------------------
# Random generators
# ---------------------------------------------------------------------------

def random_uniform(m: int, n: int, k: int, density: float, seed: int):
    """Each facility covers each centre independently with probability
    ``density``. Coverage sets overlap only by chance."""
    _check(m, n, k)
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must lie in [0, 1]")
    rng = np.random.default_rng(seed)
    A = rng.random((m, n)) < density
    W = population_weights(n, rng)
    meta = {"instance_type": "random_uniform", "m": m, "n": n, "k": k,
            "density": density, "seed": seed}
    return A, W, k, meta


def overlapping(m: int, n: int, k: int, seed: int, n_clusters: int = 6,
                cluster_frac: float = 0.3, p_in: float = 0.5,
                p_out: float = 0.02, cluster_weight_factor: int = 4):
    """Instances where facilities compete for the same dense clusters.

    ``cluster_frac`` of the centres are split into ``n_clusters`` clusters
    with ``cluster_weight_factor`` times more population. Each facility is
    attached to one or two clusters, covering each of their centres with
    probability ``p_in``, plus scattered centres with probability ``p_out``.
    Large facilities that straddle two clusters look attractive to greedy
    but overlap heavily with each other, which is where greedy can go wrong.
    """
    _check(m, n, k)
    rng = np.random.default_rng(seed)
    n_cl = min(n, max(n_clusters, int(round(cluster_frac * n))))
    clustered = rng.permutation(n)[:n_cl]
    clusters = [c for c in np.array_split(clustered, n_clusters) if c.size]

    W = population_weights(n, rng)
    W[clustered] *= cluster_weight_factor

    A = rng.random((m, n)) < p_out
    for j in range(m):
        if not clusters:
            break
        n_attached = min(int(rng.integers(1, 3)), len(clusters))
        for c in rng.choice(len(clusters), size=n_attached, replace=False):
            members = clusters[c]
            A[j, members] |= rng.random(members.size) < p_in

    meta = {"instance_type": "overlapping", "m": m, "n": n, "k": k,
            "seed": seed, "n_clusters": n_clusters,
            "cluster_frac": cluster_frac, "p_in": p_in, "p_out": p_out,
            "cluster_weight_factor": cluster_weight_factor}
    return A, W, k, meta


def tie_heavy(m: int, n: int, k: int, density: float, seed: int,
              max_weight: int = 3):
    """Random coverage with weights in {1, ..., max_weight}.

    Small integer weights make equal marginal gains common, so these
    instances exercise the tie-breaking rule (Greedy and Lazy Greedy must
    still select identical facilities).
    """
    _check(m, n, k)
    rng = np.random.default_rng(seed)
    A = rng.random((m, n)) < density
    W = rng.integers(1, max_weight + 1, size=n).astype(np.int64)
    meta = {"instance_type": "tie_heavy", "m": m, "n": n, "k": k,
            "density": density, "seed": seed, "max_weight": max_weight}
    return A, W, k, meta


# ---------------------------------------------------------------------------
# Hand-built instances with known answers
# ---------------------------------------------------------------------------

def plan_example():
    """The 3 x 6 example from the project plan (section 14), k = 2.

    Greedy picks facility 0 (4 centres), then one of the others: 5.
    The optimum {1, 2} covers all 6, and one swap (0 -> 2) recovers it.
    """
    A = np.array([[1, 1, 1, 1, 0, 0],
                  [1, 1, 0, 0, 1, 0],
                  [0, 0, 1, 1, 0, 1]], dtype=bool)
    W = np.ones(6, dtype=np.int64)
    meta = {"instance_type": "hand_plan_example", "m": 3, "n": 6, "k": 2,
            "known_greedy": 5, "known_optimum": 6, "known_lg_ls": 6}
    return A, W, 2, meta


def greedy_trap(t: int = 10):
    """A family where greedy reaches only 3/4 of the optimum (plus 1/(2t)).

    Centres: a left block L and a right block R of t centres each (t even),
    plus one extra centre e. Facilities, k = 2:

        0  "straddler": half of L, half of R and e   (t + 1 centres)
        1  all of L                                   (t centres)
        2  all of R                                   (t centres)

    Greedy takes the straddler first (t + 1 > t), then gains only t / 2 more:
    total 3t/2 + 1. The optimum {1, 2} covers 2t. Swapping 0 -> 2 from
    greedy's {0, 1} gains t/2 - 1 > 0 for t > 2, so LG-LS reaches 2t.
    """
    if t < 4 or t % 2:
        raise ValueError("t must be an even number >= 4")
    n = 2 * t + 1
    L, R, e = np.arange(t), np.arange(t, 2 * t), 2 * t
    A = np.zeros((3, n), dtype=bool)
    A[0, L[: t // 2]] = A[0, R[: t // 2]] = A[0, e] = True
    A[1, L] = True
    A[2, R] = True
    W = np.ones(n, dtype=np.int64)
    meta = {"instance_type": "hand_greedy_trap", "m": 3, "n": n, "k": 2,
            "t": t, "known_greedy": 3 * t // 2 + 1, "known_optimum": 2 * t,
            "known_lg_ls": 2 * t}
    return A, W, 2, meta


def hand_built():
    """All hand-built instances: name -> (A, W, k, meta)."""
    return {"plan_example": plan_example(),
            "greedy_trap_t10": greedy_trap(10)}


def edge_case_instances():
    """Degenerate instances: name -> (A, W, k, meta). ``known_optimum`` is
    the correct optimum."""
    cases = {}
    A = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)
    W = np.array([3, 4, 5], dtype=np.int64)
    cases["k_zero"] = (A, W, 0, {"known_optimum": 0})
    cases["k_equals_m"] = (A, W, 2, {"known_optimum": 12})

    A = np.array([[0, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0]], dtype=bool)
    W = np.array([2, 3, 4, 100], dtype=np.int64)
    cases["empty_row_and_column"] = (A, W, 2, {"known_optimum": 9})

    A = np.array([[1, 1, 0], [0, 0, 1]], dtype=bool)
    cases["zero_weights"] = (A, np.array([0, 0, 7], dtype=np.int64), 1,
                             {"known_optimum": 7})
    cases["all_zero_weights"] = (A, np.zeros(3, dtype=np.int64), 1,
                                 {"known_optimum": 0})

    A = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)
    cases["shared_centre"] = (A, np.array([1, 10, 1], dtype=np.int64), 2,
                              {"known_optimum": 12})

    cases["all_empty"] = (np.zeros((4, 5), dtype=bool),
                          np.ones(5, dtype=np.int64), 2,
                          {"known_optimum": 0})
    cases["no_facilities"] = (np.zeros((0, 3), dtype=bool),
                              np.array([1, 2, 3], dtype=np.int64), 0,
                              {"known_optimum": 0})
    cases["no_centres"] = (np.zeros((3, 0), dtype=bool),
                           np.zeros(0, dtype=np.int64), 2,
                           {"known_optimum": 0})
    # Identical facilities: every pair ties.
    cases["identical_facilities"] = (np.ones((5, 4), dtype=bool),
                                     np.array([1, 2, 3, 4], dtype=np.int64),
                                     3, {"known_optimum": 10})
    for name, (A, W, k, meta) in cases.items():
        meta.update({"instance_type": f"edge_{name}", "m": A.shape[0],
                     "n": A.shape[1], "k": k})
    return cases


# ---------------------------------------------------------------------------
# Shared .npz format
# ---------------------------------------------------------------------------

def save_instance(path, A, W, k, meta=None) -> None:
    """Save as .npz with keys A, W, k; meta (if any) goes to a .json file
    next to it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, A=np.asarray(A, dtype=bool),
             W=np.asarray(W, dtype=np.int64), k=np.int64(k))
    if meta is not None:
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def load_instance(path):
    """Load an .npz instance. Returns (A, W, k)."""
    with np.load(path) as data:
        return (data["A"].astype(bool), data["W"].astype(np.int64),
                int(data["k"]))
