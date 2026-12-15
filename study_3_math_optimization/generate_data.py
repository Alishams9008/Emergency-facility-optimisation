"""Synthetic instance generators for Study 3 (LP relaxation and ILP).

Every instance follows the shared convention from the project plan:

    A : bool array, shape (m, n). A[j, i] is True if facility j covers centre i.
    W : int array, shape (n,). Nonnegative population weights.
    k : int, 0 <= k <= m. Facility budget.

These are abstract coverage instances, not models of real geography. Each
random generator takes an explicit seed and returns a ``meta`` dict that
records every parameter needed to regenerate the instance.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Population weights
# ---------------------------------------------------------------------------

def population_weights(n: int, rng: np.random.Generator,
                       low: int = 1, high: int = 1000) -> np.ndarray:
    """Positive integer weights with a right-skewed (lognormal) shape.

    Real population counts are skewed: a few dense centres and many small
    ones. Values are clipped to [low, high] and rounded to integers.
    """
    raw = rng.lognormal(mean=np.log(100), sigma=1.0, size=n)
    return np.clip(np.rint(raw), low, high).astype(np.int64)


def _check_k(k: int, m: int) -> None:
    if not 0 <= k <= m:
        raise ValueError(f"budget k={k} must satisfy 0 <= k <= m={m}")


# ---------------------------------------------------------------------------
# Random generators
# ---------------------------------------------------------------------------

def random_uniform(m: int, n: int, k: int, density: float, seed: int):
    """Each facility covers each centre independently with probability ``density``."""
    _check_k(k, m)
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must lie in [0, 1]")
    rng = np.random.default_rng(seed)
    A = rng.random((m, n)) < density
    W = population_weights(n, rng)
    meta = {"instance_type": "random_uniform", "m": m, "n": n, "k": k,
            "density": density, "seed": seed}
    return A, W, k, meta


def overlapping(m: int, n: int, k: int, seed: int, n_hotspots: int = 5,
                hotspot_frac: float = 0.15, p_hot: float = 0.6,
                p_background: float = 0.03, hot_weight_factor: int = 5):
    """Instances in which facilities compete for the same dense hotspots.

    Centres are split into ``n_hotspots`` hotspot clusters (``hotspot_frac`` of
    all centres, with population multiplied by ``hot_weight_factor``) and a
    sparse background. Each facility is attached to one or two hotspots and
    covers centres there with probability ``p_hot``, plus background centres
    with probability ``p_background``. Many facilities therefore cover the
    same valuable centres, which is the regime where greedy, LP and ILP are
    expected to differ most.
    """
    _check_k(k, m)
    if n_hotspots < 1:
        raise ValueError("n_hotspots must be at least 1")
    rng = np.random.default_rng(seed)

    n_hot = max(n_hotspots, int(round(hotspot_frac * n)))
    n_hot = min(n_hot, n)
    perm = rng.permutation(n)
    hot_centres = perm[:n_hot]
    clusters = np.array_split(hot_centres, n_hotspots)

    W = population_weights(n, rng)
    W[hot_centres] *= hot_weight_factor

    A = rng.random((m, n)) < p_background
    for j in range(m):
        n_attached = rng.integers(1, 3)  # 1 or 2 hotspots
        for h in rng.choice(n_hotspots, size=min(n_attached, n_hotspots),
                            replace=False):
            members = clusters[h]
            A[j, members] |= rng.random(members.size) < p_hot

    meta = {"instance_type": "overlapping", "m": m, "n": n, "k": k,
            "seed": seed, "n_hotspots": n_hotspots,
            "hotspot_frac": hotspot_frac, "p_hot": p_hot,
            "p_background": p_background,
            "hot_weight_factor": hot_weight_factor}
    return A, W, k, meta


# ---------------------------------------------------------------------------
# Hand-built instances with known answers
# ---------------------------------------------------------------------------

def _sets_to_matrix(sets, n: int) -> np.ndarray:
    A = np.zeros((len(sets), n), dtype=bool)
    for j, s in enumerate(sets):
        A[j, list(s)] = True
    return A


def plan_example():
    """The 3 x 6 example from the project plan (section 14).

    Greedy covers 5, the optimum covers 6 (facilities 1 and 2).
    Known answers: ILP = 6, LP = 6.
    """
    A = np.array([[1, 1, 1, 1, 0, 0],
                  [1, 1, 0, 0, 1, 0],
                  [0, 0, 1, 1, 0, 1]], dtype=bool)
    W = np.ones(6, dtype=np.int64)
    meta = {"instance_type": "hand_plan_example", "m": 3, "n": 6, "k": 2,
            "known_ilp": 6, "known_lp": 6.0}
    return A, W, 2, meta


FANO_LINES = [(0, 1, 2), (0, 3, 4), (0, 5, 6), (1, 3, 5),
              (1, 4, 6), (2, 3, 6), (2, 4, 5)]


def fano_plane():
    """Fano plane: 7 centres, 7 facilities of 3 centres each, k = 2.

    Any two facilities share exactly one centre, so the best pair covers 5.
    Setting every x_j = 2/7 gives each centre y_i = 6/7, so the LP value
    is 6. Known answers: ILP = 5, LP = 6 (a strict integrality gap).
    """
    A = _sets_to_matrix(FANO_LINES, 7)
    W = np.ones(7, dtype=np.int64)
    meta = {"instance_type": "hand_fano_plane", "m": 7, "n": 7, "k": 2,
            "known_ilp": 5, "known_lp": 6.0}
    return A, W, 2, meta


def edge_case_instances():
    """Small degenerate instances. Returns a dict name -> (A, W, k, meta).

    Each ``meta`` contains ``known_ilp``, the correct optimum.
    """
    cases = {}

    # Budget zero: nothing can be selected.
    A = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)
    W = np.array([3, 4, 5], dtype=np.int64)
    cases["k_zero"] = (A, W, 0, {"known_ilp": 0})

    # Budget equal to m: everything coverable is covered.
    cases["k_equals_m"] = (A, W, 2, {"known_ilp": 12})

    # A facility that covers nothing, and a centre nobody covers.
    A = np.array([[0, 0, 0, 0],
                  [1, 1, 0, 0],
                  [0, 1, 1, 0]], dtype=bool)
    W = np.array([2, 3, 4, 100], dtype=np.int64)
    cases["empty_row_and_column"] = (A, W, 2, {"known_ilp": 9})

    # Zero-weight centres.
    A = np.array([[1, 1, 0], [0, 0, 1]], dtype=bool)
    W = np.array([0, 0, 7], dtype=np.int64)
    cases["zero_weights"] = (A, W, 1, {"known_ilp": 7})

    # All weights zero: objective 0, relative metrics undefined (N/A).
    cases["all_zero_weights"] = (A, np.zeros(3, dtype=np.int64), 1,
                                 {"known_ilp": 0})

    # Double counting check: two facilities share centre 1.
    A = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)
    W = np.array([1, 10, 1], dtype=np.int64)
    cases["shared_centre"] = (A, W, 2, {"known_ilp": 12})

    # No facilities at all.
    cases["no_facilities"] = (np.zeros((0, 3), dtype=bool),
                              np.array([1, 2, 3], dtype=np.int64), 0,
                              {"known_ilp": 0})

    # No centres at all.
    cases["no_centres"] = (np.zeros((3, 0), dtype=bool),
                           np.zeros(0, dtype=np.int64), 2,
                           {"known_ilp": 0})

    for name, (A, W, k, meta) in cases.items():
        meta.update({"instance_type": f"edge_{name}", "m": A.shape[0],
                     "n": A.shape[1], "k": k})
    return cases


# ---------------------------------------------------------------------------
# Input / output in the shared .npz format
# ---------------------------------------------------------------------------

def save_npz(path, A, W, k) -> None:
    """Save an instance with the keys A, W, k (project-wide convention)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, A=np.asarray(A, dtype=bool),
                        W=np.asarray(W, dtype=np.int64), k=np.int64(k))


def load_npz(path):
    """Load an instance saved with keys A, W, k. Returns (A, W, k)."""
    with np.load(path) as data:
        A = data["A"].astype(bool)
        W = data["W"].astype(np.int64)
        k = int(data["k"])
    validate_instance(A, W, k)
    return A, W, k


def validate_instance(A, W, k) -> None:
    """Raise ValueError if an instance breaks the shared convention."""
    A = np.asarray(A)
    W = np.asarray(W)
    if A.ndim != 2:
        raise ValueError(f"A must be 2-D, got shape {A.shape}")
    m, n = A.shape
    if W.shape != (n,):
        raise ValueError(f"W must have shape ({n},), got {W.shape}")
    if np.any(W < 0):
        raise ValueError("population weights must be nonnegative")
    _check_k(int(k), m)
