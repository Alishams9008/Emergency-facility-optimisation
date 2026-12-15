"""Correctness tests for Study 2 (Greedy, Lazy Greedy, LG-LS).

Run from this directory:

    python -m pytest tests.py -v

Covers the project plan's mandatory checks (section 19) that apply to this
track: Greedy vs Lazy Greedy selections, hybrid >= Lazy Greedy, approximation
never above the exact optimum, budget, duplicates, empty coverage sets and
double counting. The exact optimum comes from an independent brute force.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

import generate_data as gd
from algorithms import (brute_force_optimum, evaluate, greedy, lazy_greedy,
                        lg_ls, local_search, solve_greedy, solve_lazy_greedy,
                        solve_lg_ls, swap_delta)

GREEDY_BOUND = 1 - 1 / math.e
METHODS = {"greedy": greedy, "lazy": lazy_greedy, "lg_ls": lg_ls}
WRAPPERS = {"greedy": solve_greedy, "lazy": solve_lazy_greedy,
            "lg_ls": solve_lg_ls}


def small_random_instances():
    """Small instances of every random type, cheap enough for brute force."""
    out = []
    for seed in range(15):
        for m, k in ((8, 2), (10, 3), (12, 4)):
            out.append(gd.random_uniform(m, 40, k, 0.15, seed))
            out.append(gd.overlapping(m, 60, k, seed))
            out.append(gd.tie_heavy(m, 30, k, 0.2, seed))
    return out


SMALL = small_random_instances()


def ids(instances):
    return [f"{meta['instance_type']}_m{meta['m']}_k{meta['k']}_s{meta['seed']}"
            for *_, meta in instances]


# ---------------------------------------------------------------------------
# Shared objective
# ---------------------------------------------------------------------------

def test_evaluate_counts_each_centre_once():
    A = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)
    W = np.array([1, 10, 1])
    assert evaluate(A, W, [0, 1]) == 12           # centre 1 counted once
    assert evaluate(A, W, []) == 0


@pytest.mark.parametrize("name", list(METHODS))
def test_reported_objective_matches_evaluator(name):
    for A, W, k, _ in SMALL:
        r = METHODS[name](A, W, k)
        assert r["objective"] == evaluate(A, W, r["selected"])


# ---------------------------------------------------------------------------
# Greedy vs Lazy Greedy (RQ3)
# ---------------------------------------------------------------------------

def lazy_equivalence_instances():
    out = list(SMALL)
    for seed in range(40):
        out.append(gd.tie_heavy(30, 50, 8, 0.1, seed, max_weight=2))
        out.append(gd.random_uniform(40, 200, 10, 0.05, seed))
        out.append(gd.overlapping(50, 300, 10, seed))
    # All-ones weights: maximal ties.
    for seed in range(20):
        A, _, k, meta = gd.random_uniform(25, 40, 6, 0.15, seed)
        out.append((A, np.ones(40, dtype=np.int64), k,
                    dict(meta, instance_type="unit_weights")))
    return out


def test_lazy_greedy_selects_exactly_what_greedy_selects():
    for A, W, k, meta in lazy_equivalence_instances():
        g, lz = greedy(A, W, k), lazy_greedy(A, W, k)
        assert g["selected"] == lz["selected"], meta   # same order too
        assert g["gains"] == lz["gains"], meta
        assert g["objective"] == lz["objective"], meta


def test_lazy_never_uses_more_evaluations_than_greedy():
    for A, W, k, meta in lazy_equivalence_instances():
        g, lz = greedy(A, W, k), lazy_greedy(A, W, k)
        assert lz["marginal_evaluations"] <= g["marginal_evaluations"], meta


def test_greedy_evaluation_count_formula():
    # Greedy evaluates every unselected facility in each round it runs.
    A, W, k, _ = gd.random_uniform(30, 200, 5, 0.1, seed=3)
    r = greedy(A, W, k)
    rounds = len(r["selected"])
    assert r["marginal_evaluations"] == sum(30 - i for i in range(rounds))


def test_greedy_gains_are_nonincreasing():
    for A, W, k, _ in SMALL:
        gains = greedy(A, W, k)["gains"]
        assert all(a >= b for a, b in zip(gains, gains[1:]))


def test_tie_break_prefers_lowest_index():
    A = np.ones((5, 4), dtype=bool)
    W = np.array([1, 2, 3, 4])
    assert greedy(A, W, 3)["selected"] == [0]   # then gains are 0: stop
    assert lazy_greedy(A, W, 3)["selected"] == [0]
    A = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=bool)
    W = np.array([5, 5, 5])
    assert greedy(A, W, 2)["selected"] == [0, 1]
    assert lazy_greedy(A, W, 2)["selected"] == [0, 1]


# ---------------------------------------------------------------------------
# Against the exact optimum (RQ2)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("inst", SMALL, ids=ids(SMALL))
def test_never_above_optimum_and_within_greedy_bound(inst):
    A, W, k, _ = inst
    opt = brute_force_optimum(A, W, k)["objective"]
    for name, method in METHODS.items():
        value = method(A, W, k)["objective"]
        assert value <= opt, name
        assert value >= GREEDY_BOUND * opt - 1e-9, name


def test_brute_force_matches_naive_enumeration():
    for A, W, k, _ in SMALL[:30]:
        best = max((evaluate(A, W, c) for r in range(k + 1)
                    for c in itertools.combinations(range(A.shape[0]), r)),
                   default=0)
        assert brute_force_optimum(A, W, k)["objective"] == best


@pytest.mark.parametrize("name", ["plan_example", "greedy_trap_t10"])
def test_hand_built_known_answers(name):
    A, W, k, meta = gd.hand_built()[name]
    assert greedy(A, W, k)["objective"] == meta["known_greedy"]
    assert lazy_greedy(A, W, k)["objective"] == meta["known_greedy"]
    assert lg_ls(A, W, k)["objective"] == meta["known_lg_ls"]
    assert brute_force_optimum(A, W, k)["objective"] == meta["known_optimum"]


def test_plan_example_one_swap_recovers_optimum():
    A, W, k, _ = gd.plan_example()
    r = lg_ls(A, W, k)
    assert r["lazy_selected"] == [0, 1]
    assert r["swaps"] == [(0, 2, 1)]
    assert r["trace"] == [5, 6]
    assert r["selected"] == [1, 2]


@pytest.mark.parametrize("t", [4, 6, 10, 20])
def test_greedy_trap_family(t):
    A, W, k, _ = gd.greedy_trap(t)
    assert greedy(A, W, k)["objective"] == 3 * t // 2 + 1
    assert lg_ls(A, W, k)["objective"] == 2 * t


# ---------------------------------------------------------------------------
# Local search (RQ4)
# ---------------------------------------------------------------------------

def test_hybrid_never_worse_than_lazy_greedy():
    for A, W, k, meta in lazy_equivalence_instances():
        lz, h = lazy_greedy(A, W, k), lg_ls(A, W, k)
        assert h["objective"] >= lz["objective"], meta
        assert h["initial_objective"] == lz["objective"], meta


def test_trace_strictly_increases_and_matches_swaps():
    for A, W, k, _ in lazy_equivalence_instances():
        r = lg_ls(A, W, k)
        trace = r["trace"]
        assert all(b > a for a, b in zip(trace, trace[1:]))
        assert len(trace) == len(r["swaps"]) + 1
        assert trace[-1] == r["objective"]
        assert [d for *_, d in r["swaps"]] == list(np.diff(trace))


def test_swap_delta_matches_full_recompute():
    """The coverage-count shortcut must equal recomputing from scratch."""
    rng = np.random.default_rng(0)
    for A, W, k, _ in SMALL[:60]:
        m = A.shape[0]
        S = sorted(rng.choice(m, size=k, replace=False).tolist())
        cnt = A[S].sum(axis=0)
        base = evaluate(A, W, S)
        for p in S:
            for q in sorted(set(range(m)) - set(S)):
                new = sorted(set(S) - {p} | {q})
                assert swap_delta(A, W, cnt, p, q) == evaluate(A, W, new) - base


def test_local_search_result_is_a_local_optimum():
    """When the swap cap is not hit, no single swap improves the result."""
    for A, W, k, _ in SMALL:
        r = lg_ls(A, W, k, max_swaps=100)
        assert not r["hit_swap_cap"]
        S, m = r["selected"], A.shape[0]
        if len(S) < k:
            continue  # greedy stopped early: already optimal
        for p in S:
            for q in set(range(m)) - set(S):
                new = sorted(set(S) - {p} | {q})
                assert evaluate(A, W, new) <= r["objective"]


def test_best_swap_is_chosen_with_lowest_index_ties():
    A, W, k, _ = gd.random_uniform(15, 60, 4, 0.15, seed=11)
    start = [0, 1, 2, 3]
    r = local_search(A, W, k, start, max_swaps=1)
    cnt = A[start].sum(axis=0)
    deltas = {(p, q): swap_delta(A, W, cnt, p, q)
              for p in start for q in range(4, 15)}
    best = max(deltas.values())
    if best > 0:
        expected = min(pq for pq, d in deltas.items() if d == best)
        assert r["swaps"][0][:2] == expected
        assert r["swaps"][0][2] == best
    else:
        assert r["swaps"] == []


def test_swap_cap_is_respected():
    A, W, k, _ = gd.overlapping(40, 200, 8, seed=1)
    r = local_search(A, W, k, list(range(k)), max_swaps=2)
    assert len(r["swaps"]) <= 2
    r0 = local_search(A, W, k, list(range(k)), max_swaps=0)
    assert r0["swaps"] == [] and r0["objective"] == r0["initial_objective"]


def test_local_search_rejects_bad_initial_solutions():
    A, W, k, _ = gd.plan_example()
    with pytest.raises(ValueError):
        local_search(A, W, k, [0, 0])
    with pytest.raises(ValueError):
        local_search(A, W, k, [0, 1, 2])


# ---------------------------------------------------------------------------
# Feasibility: budget, duplicates, edge cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(METHODS))
def test_budget_and_no_duplicates(name):
    for A, W, k, _ in lazy_equivalence_instances():
        sel = METHODS[name](A, W, k)["selected"]
        assert len(sel) <= k
        assert len(set(sel)) == len(sel)
        assert all(0 <= j < A.shape[0] for j in sel)


EDGE = gd.edge_case_instances()


@pytest.mark.parametrize("case", list(EDGE))
@pytest.mark.parametrize("name", list(METHODS))
def test_edge_cases(case, name):
    A, W, k, meta = EDGE[case]
    r = METHODS[name](A, W, k)
    assert r["objective"] == meta["known_optimum"]
    assert len(r["selected"]) <= k


def test_empty_facility_is_never_selected():
    A, W, k, _ = EDGE["empty_row_and_column"]
    for method in METHODS.values():
        assert 0 not in method(A, W, k)["selected"]


def test_k_larger_than_m_is_capped():
    A = np.array([[1, 0], [0, 1]], dtype=bool)
    W = np.array([2, 3])
    for method in METHODS.values():
        r = method(A, W, 5)
        assert r["objective"] == 5 and len(r["selected"]) == 2


def test_invalid_inputs_raise():
    A = np.array([[1, 0]], dtype=bool)
    with pytest.raises(ValueError):
        greedy(A, np.array([1, -1]), 1)
    with pytest.raises(ValueError):
        greedy(A, np.array([1, 1, 1]), 1)
    with pytest.raises(ValueError):
        lazy_greedy(A, np.array([1, 1]), -1)


def test_inputs_are_not_modified():
    A, W, k, _ = gd.overlapping(20, 100, 5, seed=2)
    A0, W0 = A.copy(), W.copy()
    for method in METHODS.values():
        method(A, W, k)
    assert np.array_equal(A, A0) and np.array_equal(W, W0)


# ---------------------------------------------------------------------------
# Integration wrappers (comparative_evaluation/benchmark.py)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(WRAPPERS))
def test_wrapper_format(name):
    A, W, k, _ = gd.overlapping(20, 100, 5, seed=4)
    r = WRAPPERS[name](A, W, k)
    assert isinstance(r, dict)
    assert all(type(j) is int for j in r["selected"])
    assert type(r["objective"]) is int
    assert r["objective"] == evaluate(A, W, r["selected"])
    assert type(r["marginal_evaluations"]) is int
    assert r["upper_bound"] is None


def test_wrappers_accept_integer_matrices():
    A, W, k, _ = gd.plan_example()
    r = solve_lg_ls(A.astype(int), W.tolist(), np.int64(k))
    assert r["objective"] == 6


# ---------------------------------------------------------------------------
# Data generators and .npz format
# ---------------------------------------------------------------------------

def test_generators_are_reproducible():
    for gen, args in ((gd.random_uniform, (20, 50, 3, 0.1)),
                      (gd.overlapping, (20, 50, 3)),
                      (gd.tie_heavy, (20, 50, 3, 0.1))):
        A1, W1, *_ = gen(*args, seed=7)
        A2, W2, *_ = gen(*args, seed=7)
        assert np.array_equal(A1, A2) and np.array_equal(W1, W2)
        assert A1.dtype == bool and W1.dtype == np.int64 and W1.min() >= 1


def test_npz_round_trip(tmp_path):
    A, W, k, meta = gd.overlapping(10, 30, 3, seed=0)
    gd.save_instance(tmp_path / "inst.npz", A, W, k, meta)
    A2, W2, k2 = gd.load_instance(tmp_path / "inst.npz")
    assert np.array_equal(A, A2) and np.array_equal(W, W2) and k == k2
    assert (tmp_path / "inst.json").exists()
