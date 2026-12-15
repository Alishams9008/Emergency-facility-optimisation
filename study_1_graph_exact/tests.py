"""Correctness tests for Study 1 (Dijkstra, coverage matrix, exhaustive search).

Run from this directory:

    python -m pytest tests.py -v

Covers the project plan's mandatory checks (section 19) for this track:
Dijkstra vs NetworkX, disconnected graphs, empty coverage sets, facility
budget, duplicate facilities and double counting. Exhaustive search is
checked against an independent itertools brute force. (Exhaustive vs ILP is
checked in the integrated benchmark.)
"""

from __future__ import annotations

import itertools
import math

import networkx as nx
import numpy as np
import pytest

import generate_data as gd
from algorithms import (build_instance, candidate_distances, coverage_matrix,
                        dijkstra, evaluate, exhaustive_search,
                        solve_exhaustive, threshold_from_percentile)

PLAN_A = np.array([[1, 1, 1, 1, 0, 0],
                   [1, 1, 0, 0, 1, 0],
                   [0, 0, 1, 1, 0, 1]], dtype=bool)
PLAN_W = np.ones(6, dtype=np.int64)


def brute_force(A, W, k):
    """Independent reference: try every combination with itertools."""
    m = A.shape[0]
    k = min(k, m)
    return max((evaluate(A, W, c) for c in itertools.combinations(range(m), k)),
               default=0)


def random_instance(m, n, k, density, seed):
    rng = np.random.default_rng(seed)
    A = rng.random((m, n)) < density
    W = rng.integers(1, 50, size=n).astype(np.int64)
    return A, W, k


# ---------------------------------------------------------------------------
# Dijkstra
# ---------------------------------------------------------------------------

# Both joined-up cities and cities left as separate islands (connect=False).
CITIES = [gd.make_city(V, d, s, connect=c) for V in (20, 60, 150)
          for d in ("sparse", "dense") for s in range(3) for c in (True, False)]


@pytest.mark.parametrize("city", CITIES,
                         ids=[f"V{c['meta']['V']}_{c['meta']['density']}"
                              f"_s{c['meta']['seed']}_conn{c['meta']['connect']}"
                              for c in CITIES])
def test_dijkstra_matches_networkx(city):
    G = city["G"]
    for source in city["candidates"]:
        ours = dijkstra(city["adj"], int(source))
        ref = nx.single_source_dijkstra_path_length(G, int(source))
        for v in range(G.number_of_nodes()):
            if v in ref:
                assert ours[v] == pytest.approx(ref[v], rel=1e-12, abs=1e-12)
            else:
                assert math.isinf(ours[v])       # unreachable


def test_dijkstra_hand_checked():
    # 0 -1- 1 -1- 2, plus a slow direct road 0 -5- 2. Best 0 -> 2 is 2.
    G = gd.from_edges(4, [(0, 1, 1.0), (1, 2, 1.0), (0, 2, 5.0)])
    dist = dijkstra(gd.to_adjacency(G), 0)
    assert list(dist[:3]) == [0.0, 1.0, 2.0]
    assert math.isinf(dist[3])                   # node 3 has no roads


def test_disconnected_graph_centres_are_never_covered():
    # Two islands: {0, 1} and {2, 3}. Facility at 0 cannot reach 2 or 3,
    # however large T is.
    G = gd.from_edges(4, [(0, 1, 1.0), (2, 3, 1.0)])
    D = candidate_distances(gd.to_adjacency(G), [0])
    A = coverage_matrix(D, T=1e9)
    assert A.tolist() == [[True, True, False, False]]


def test_some_test_cities_are_disconnected():
    # Make sure the Dijkstra test really exercises the unreachable case.
    assert any(not c["meta"]["connected"] for c in CITIES)


@pytest.mark.parametrize("V", [50, 100, 400])
def test_default_cities_are_connected(V):
    city = gd.make_city(V, "sparse", 0)
    assert city["meta"]["connected"]
    # c islands need exactly c - 1 extra roads.
    raw = gd.make_city(V, "sparse", 0, connect=False)
    assert city["meta"]["added_roads"] == raw["meta"]["components"] - 1


def test_adjacency_rejects_bad_weights():
    with pytest.raises(ValueError):
        gd.to_adjacency(gd.from_edges(2, [(0, 1, 0.0)]))


# ---------------------------------------------------------------------------
# Coverage matrix
# ---------------------------------------------------------------------------

def test_coverage_matrix_shape_and_threshold():
    city = gd.make_city(80, "sparse", 1)
    A, W, k, T, D = build_instance(city, 3)
    assert A.shape == (city["meta"]["m"], 80) and A.dtype == bool
    assert np.array_equal(A, D <= T)
    # Each facility covers at least the node it stands on (distance 0).
    for j, c in enumerate(city["candidates"]):
        assert A[j, c]


def test_larger_threshold_never_covers_less():
    city = gd.make_city(80, "dense", 2)
    D = candidate_distances(city["adj"], city["candidates"])
    A_small = coverage_matrix(D, threshold_from_percentile(D, 10))
    A_big = coverage_matrix(D, threshold_from_percentile(D, 30))
    assert np.all(A_big[A_small])


# ---------------------------------------------------------------------------
# Exhaustive search
# ---------------------------------------------------------------------------

def test_plan_example_optimum_is_6():
    r = exhaustive_search(PLAN_A, PLAN_W, 2)
    assert r["objective"] == 6 and r["selected"] == [1, 2]


@pytest.mark.parametrize("seed", range(20))
def test_exhaustive_matches_brute_force(seed):
    for m, k in ((6, 2), (8, 3), (10, 4)):
        A, W, k = random_instance(m, 30, k, 0.2, seed)
        r = exhaustive_search(A, W, k)
        assert r["objective"] == brute_force(A, W, k)
        assert evaluate(A, W, r["selected"]) == r["objective"]


@pytest.mark.parametrize("m,k", [(5, 0), (5, 1), (6, 3), (10, 4), (12, 6)])
def test_combination_count_is_binomial(m, k):
    A, W, k = random_instance(m, 10, k, 0.3, 0)
    assert exhaustive_search(A, W, k)["combinations"] == math.comb(m, k)


def test_ties_return_lexicographically_first_set():
    A = np.eye(4, dtype=bool)                    # every facility covers 1
    W = np.ones(4, dtype=np.int64)
    assert exhaustive_search(A, W, 2)["selected"] == [0, 1]


def test_on_graph_derived_instance():
    city = gd.make_city(50, "sparse", 3)
    A, W, k, T, D = build_instance(city, 3)
    assert exhaustive_search(A, W, k)["objective"] == brute_force(A, W, k)


# ---------------------------------------------------------------------------
# Edge cases and the mandatory checks
# ---------------------------------------------------------------------------

def test_evaluate_counts_each_centre_once():
    A = np.array([[1, 1, 0], [1, 1, 1]], dtype=bool)
    W = np.array([10, 20, 30], dtype=np.int64)
    assert evaluate(A, W, [0, 1]) == 60          # not 10+20+10+20+30


@pytest.mark.parametrize("seed", range(10))
def test_budget_and_no_duplicates(seed):
    A, W, k = random_instance(9, 20, 3, 0.25, seed)
    sel = exhaustive_search(A, W, k)["selected"]
    assert len(sel) <= k and len(set(sel)) == len(sel)
    assert all(0 <= j < 9 for j in sel)


def test_empty_coverage_rows_and_columns():
    A = np.zeros((4, 5), dtype=bool)
    A[2, 1] = True                               # only one facility covers
    W = np.array([5, 7, 0, 3, 1], dtype=np.int64)
    r = exhaustive_search(A, W, 2)
    assert r["objective"] == 7 and 2 in r["selected"]


def test_all_zero_matrix():
    r = exhaustive_search(np.zeros((3, 4), dtype=bool), np.ones(4), 2)
    assert r["objective"] == 0


def test_k_zero():
    r = exhaustive_search(PLAN_A, PLAN_W, 0)
    assert r["objective"] == 0 and r["selected"] == []


def test_k_larger_than_m_is_capped():
    r = exhaustive_search(PLAN_A, PLAN_W, 10)
    assert r["selected"] == [0, 1, 2] and r["objective"] == 6


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        exhaustive_search(PLAN_A, PLAN_W, -1)
    with pytest.raises(ValueError):
        exhaustive_search(PLAN_A, np.ones(5), 2)          # wrong W shape
    with pytest.raises(ValueError):
        exhaustive_search(PLAN_A, -PLAN_W, 2)             # negative weight


def test_inputs_are_not_modified():
    A, W = PLAN_A.copy(), PLAN_W.copy()
    exhaustive_search(A, W, 2)
    assert np.array_equal(A, PLAN_A) and np.array_equal(W, PLAN_W)


def test_wrapper_format():
    r = solve_exhaustive(PLAN_A.astype(int), PLAN_W, 2)  # int matrix is fine
    assert r["selected"] == [1, 2] and r["objective"] == 6
    assert r["status"] == "optimal" and r["upper_bound"] is None
    assert all(type(j) is int for j in r["selected"])


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def test_generator_is_reproducible():
    a, b = gd.make_city(100, "dense", 7), gd.make_city(100, "dense", 7)
    assert nx.utils.graphs_equal(a["G"], b["G"])
    assert np.array_equal(a["W"], b["W"])
    assert np.array_equal(a["candidates"], b["candidates"])


def test_candidates_are_about_20_percent():
    city = gd.make_city(200, "sparse", 0)
    assert city["meta"]["m"] == 40 and len(set(city["candidates"])) == 40


def test_denser_setting_has_more_roads():
    assert gd.make_city(200, "dense", 0)["meta"]["E"] > \
        gd.make_city(200, "sparse", 0)["meta"]["E"]


def test_npz_round_trip(tmp_path):
    gd.save_instance(tmp_path / "x", PLAN_A, PLAN_W, 2, {"seed": 0})
    A, W, k = gd.load_instance(tmp_path / "x")
    assert np.array_equal(A, PLAN_A) and np.array_equal(W, PLAN_W) and k == 2
    assert (tmp_path / "x.json").exists()
