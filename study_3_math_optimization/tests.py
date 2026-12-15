"""Correctness tests for Study 3 (LP relaxation and ILP).

Run from this directory:  python -m pytest tests.py -v

Covers the Study 3 share of the mandatory checks (project plan, section 19):
ILP equals the exact optimum, LP >= exact optimum, facility budget, no
duplicate facilities, empty coverage sets, no double counting, plus solver
status handling and the shared .npz format.
"""

import itertools

import numpy as np
import pytest

import generate_data as gd
from algorithms import (build_model, certified_upper_bound, evaluate,
                        is_proven_optimal, solve, solve_bound, solve_ilp,
                        solve_lp)

TOL = 1e-6


def brute_force(A, W, k):
    """Independent exact optimum by enumerating every set of min(k, m) sites.

    Choosing exactly min(k, m) sites is enough: adding a facility can never
    reduce coverage, so some optimum uses the whole budget.
    """
    m = A.shape[0]
    size = min(k, m)
    best = 0
    for combo in itertools.combinations(range(m), size):
        best = max(best, evaluate(A, W, combo))
    return best


def lp_at_least(lp_value, exact):
    """LP >= exact, allowing for floating-point error relative to the size."""
    return lp_value >= exact - TOL * max(1.0, abs(exact))


def random_small_instances(count=40):
    """Small random instances (both generator types) for brute-force checks."""
    for seed in range(count):
        rng = np.random.default_rng(10_000 + seed)
        m = int(rng.integers(3, 13))
        n = int(rng.integers(5, 41))
        k = int(rng.integers(1, min(4, m) + 1))
        if seed % 2 == 0:
            A, W, k, _ = gd.random_uniform(m, n, k, density=0.2, seed=seed)
        else:
            A, W, k, _ = gd.overlapping(m, n, k, seed=seed, n_hotspots=3)
        yield seed, A, W, k


SMALL = list(random_small_instances())


# ---------------------------------------------------------------------------
# Shared evaluator
# ---------------------------------------------------------------------------

class TestEvaluate:
    def test_counts_shared_centre_once(self):
        A = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)
        W = np.array([1, 10, 1])
        assert evaluate(A, W, [0, 1]) == 12  # not 1 + 10 + 10 + 1

    def test_empty_selection(self):
        A = np.array([[1, 1]], dtype=bool)
        assert evaluate(A, np.array([3, 4]), []) == 0

    def test_rejects_duplicates(self):
        A = np.eye(3, dtype=bool)
        with pytest.raises(ValueError):
            evaluate(A, np.ones(3), [1, 1])

    @pytest.mark.parametrize("bad", [[-1], [3]])
    def test_rejects_out_of_range(self, bad):
        A = np.eye(3, dtype=bool)
        with pytest.raises(ValueError):
            evaluate(A, np.ones(3), bad)


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def test_model_shape_and_entries():
    A, W, k, _ = gd.plan_example()
    model = build_model(A, W, k)
    m, n = A.shape
    assert model.A_ub.shape == (n + 1, m + n)
    assert model.b_ub.tolist() == [k] + [0] * n
    assert model.c.tolist() == [0] * m + (-W).tolist()
    # nnz = budget row (m) + coverage entries (nnz(A)) + identity on y (n)
    assert model.A_ub.nnz == m + int(A.sum()) + n
    dense = model.A_ub.toarray()
    assert np.array_equal(dense[0, :m], np.ones(m))
    assert np.array_equal(dense[1:, :m], -A.T.astype(float))
    assert np.array_equal(dense[1:, m:], np.eye(n))


# ---------------------------------------------------------------------------
# Hand-built instances with known answers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("make", [gd.plan_example, gd.fano_plane])
def test_known_answers(make):
    A, W, k, meta = make()
    ilp = solve_ilp(A, W, k)
    lp = solve_lp(A, W, k)
    assert ilp["status"] == "optimal"
    assert ilp["objective"] == meta["known_ilp"]
    assert lp["status"] == "optimal"
    assert lp["upper_bound"] == pytest.approx(meta["known_lp"], abs=TOL)


def test_fano_strict_integrality_gap():
    A, W, k, _ = gd.fano_plane()
    lp = solve_lp(A, W, k)
    ilp = solve_ilp(A, W, k)
    assert lp["upper_bound"] > ilp["objective"] + 0.5
    assert lp["n_fractional"] > 0  # the LP optimum is not integral


def test_plan_example_selects_optimal_pair():
    A, W, k, _ = gd.plan_example()
    assert sorted(solve_ilp(A, W, k)["selected"].tolist()) == [1, 2]


@pytest.mark.parametrize("name", list(gd.edge_case_instances()))
def test_edge_cases(name):
    A, W, k, meta = gd.edge_case_instances()[name]
    ilp = solve_ilp(A, W, k)
    lp = solve_lp(A, W, k)
    assert ilp["status"] == "optimal"
    assert ilp["objective"] == meta["known_ilp"]
    assert ilp["objective"] == brute_force(A, W, k)
    assert len(ilp["selected"]) <= k
    assert lp_at_least(lp["upper_bound"], ilp["objective"])


def test_empty_facility_never_needed():
    """A facility that covers nothing must not change the optimum."""
    A, W, k, meta = gd.edge_case_instances()["empty_row_and_column"]
    ilp = solve_ilp(A, W, k)
    assert ilp["objective"] == 9
    assert ilp["objective"] == evaluate(A, W, [1, 2])


def test_k_zero_selects_nothing():
    A, W, k, _ = gd.edge_case_instances()["k_zero"]
    ilp = solve_ilp(A, W, k)
    assert ilp["selected"].size == 0
    assert ilp["objective"] == 0
    assert solve_lp(A, W, k)["upper_bound"] == pytest.approx(0.0, abs=TOL)


def test_k_equals_m_covers_everything_coverable():
    A, W, _, _ = gd.random_uniform(8, 30, 1, density=0.2, seed=3)
    k = A.shape[0]
    coverable = int(W[A.any(axis=0)].sum())
    assert solve_ilp(A, W, k)["objective"] == coverable
    assert solve_lp(A, W, k)["upper_bound"] == pytest.approx(coverable)


# ---------------------------------------------------------------------------
# Random instances against an independent brute-force optimum
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("y_integer", [False, True], ids=["x_only", "xy"])
@pytest.mark.parametrize("seed,A,W,k", SMALL, ids=[f"s{s[0]}" for s in SMALL])
def test_ilp_matches_brute_force(seed, A, W, k, y_integer):
    """Both formulations must reach the same exact optimum."""
    exact = brute_force(A, W, k)
    ilp = solve_ilp(A, W, k, y_integer=y_integer)
    assert ilp["status"] == "optimal"
    assert ilp["objective"] == exact


@pytest.mark.parametrize("seed,A,W,k", SMALL, ids=[f"s{s[0]}" for s in SMALL])
def test_lp_bound_at_least_optimum(seed, A, W, k):
    exact = brute_force(A, W, k)
    lp = solve_lp(A, W, k)
    assert lp["status"] == "optimal"
    assert lp_at_least(lp["upper_bound"], exact)


@pytest.mark.parametrize("seed,A,W,k", SMALL, ids=[f"s{s[0]}" for s in SMALL])
def test_ilp_solution_is_feasible(seed, A, W, k):
    ilp = solve_ilp(A, W, k)
    sel = ilp["selected"]
    assert len(sel) <= k                              # budget
    assert len(set(sel.tolist())) == len(sel)         # no duplicates
    assert np.all((sel >= 0) & (sel < A.shape[0]))    # valid indices
    assert ilp["objective"] == evaluate(A, W, sel)    # re-scored, not trusted
    # The solver's own bound is kept and proves optimality (< 1 above).
    assert ilp["objective"] <= ilp["upper_bound"] < ilp["objective"] + 1


def test_lp_fractional_values_in_unit_interval():
    A, W, k, _ = gd.overlapping(30, 120, 4, seed=7)
    lp = solve_lp(A, W, k)
    x = lp["x_fractional"]
    assert x.shape == (30,)
    assert np.all((x >= 0) & (x <= 1))
    assert x.sum() <= k + TOL


def test_lp_never_returns_a_placement():
    A, W, k, _ = gd.fano_plane()
    lp = solve_lp(A, W, k)
    assert lp["selected"] is None
    assert lp["objective"] is None


# ---------------------------------------------------------------------------
# Solver status handling
# ---------------------------------------------------------------------------

def test_time_limit_is_not_reported_as_optimal():
    """A tiny time limit on a large instance must give status time_limit."""
    A, W, k, _ = gd.overlapping(400, 2000, 20, seed=1)
    ilp = solve_ilp(A, W, k, time_limit=0.5)
    if ilp["status"] == "optimal":
        pytest.skip("HiGHS solved the instance within the time limit")
    assert ilp["status"] == "time_limit"
    if ilp["objective"] is not None:
        # The incumbent is feasible and lies below the certified bound.
        assert len(ilp["selected"]) <= k
        assert ilp["objective"] == evaluate(A, W, ilp["selected"])
        assert ilp["upper_bound"] is not None
        assert lp_at_least(ilp["upper_bound"], ilp["objective"])


@pytest.mark.parametrize("make", [gd.plan_example, gd.fano_plane])
def test_formulations_agree_on_known_answers(make):
    A, W, k, meta = make()
    for y_integer in (False, True):
        assert solve_ilp(A, W, k, y_integer=y_integer)["objective"] == \
            meta["known_ilp"]


def test_formulation_labels():
    A, W, k, _ = gd.plan_example()
    assert solve_ilp(A, W, k)["algorithm"] == "ILP"
    assert solve_ilp(A, W, k, y_integer=True)["algorithm"] == "ILP_xy_binary"


def test_optimal_status_is_a_proof():
    """Every "optimal" answer must have a bound less than 1 above it."""
    for seed in range(10):
        A, W, k, _ = gd.overlapping(60, 300, 5, seed=seed)
        ilp = solve_ilp(A, W, k)
        if ilp["status"] == "optimal":
            assert is_proven_optimal(W, ilp["objective"], ilp["upper_bound"])


def test_loose_gap_is_not_labelled_optimal():
    """With a loose gap tolerance an unproven answer gets "gap_tolerance"."""
    seen = set()
    for seed in range(10):
        A, W, k, _ = gd.random_uniform(60, 300, 5, density=0.15, seed=seed)
        ilp = solve_ilp(A, W, k, mip_rel_gap=0.2)
        seen.add(ilp["status"])
        if ilp["status"] == "optimal":
            assert is_proven_optimal(W, ilp["objective"], ilp["upper_bound"])
        if ilp["status"] == "gap_tolerance":
            assert ilp["upper_bound"] - ilp["objective"] >= 1
    if "gap_tolerance" not in seen:
        pytest.skip("HiGHS closed the gap on every instance")


class TestProofHelpers:
    def test_integer_weights(self):
        W = np.array([3, 4])
        assert is_proven_optimal(W, 10, 10.0)
        assert is_proven_optimal(W, 10, 10.9)
        assert not is_proven_optimal(W, 10, 11.0)
        assert not is_proven_optimal(W, None, 10.0)
        assert not is_proven_optimal(W, 10, None)

    def test_float_weights_need_exact_bound(self):
        W = np.array([0.5, 1.5])
        assert is_proven_optimal(W, 2.0, 2.0)
        assert not is_proven_optimal(W, 2.0, 2.5)

    def test_certified_upper_bound_takes_tightest(self):
        assert certified_upper_bound(333704.8, 492312.0) == 333704.8
        assert certified_upper_bound(None, 7.0) == 7.0
        assert certified_upper_bound(None, None) is None


def test_ilp_result_records_runtime_and_build_time():
    A, W, k, _ = gd.plan_example()
    ilp = solve_ilp(A, W, k)
    assert ilp["runtime_ms"] >= 0 and ilp["build_ms"] >= 0
    assert ilp["marginal_evaluations"] is None


# ---------------------------------------------------------------------------
# Integration wrappers and the shared .npz format
# ---------------------------------------------------------------------------

def test_wrappers_follow_interface():
    A, W, k, _ = gd.plan_example()
    feasible = solve(A, W, k)
    bound = solve_bound(A, W, k)
    for key in ("selected", "objective", "status", "upper_bound",
                "runtime_ms", "marginal_evaluations"):
        assert key in feasible and key in bound
    assert feasible["objective"] == 6
    assert bound["selected"] is None


def test_npz_round_trip(tmp_path):
    A, W, k, _ = gd.random_uniform(10, 25, 3, density=0.3, seed=0)
    path = tmp_path / "inst.npz"
    gd.save_npz(path, A, W, k)
    A2, W2, k2 = gd.load_npz(path)
    assert A2.dtype == bool and np.array_equal(A, A2)
    assert np.array_equal(W, W2) and k2 == k


@pytest.mark.parametrize("A,W,k", [
    (np.ones((2, 3), bool), np.ones(4), 1),            # wrong W length
    (np.ones((2, 3), bool), np.array([1, -1, 1]), 1),  # negative weight
    (np.ones((2, 3), bool), np.ones(3), 3),            # k > m
    (np.ones((2, 3), bool), np.ones(3), -1),           # k < 0
    (np.ones(3, bool), np.ones(3), 1),                 # A not 2-D
])
def test_invalid_instances_rejected(A, W, k):
    with pytest.raises(ValueError):
        gd.validate_instance(A, W, k)


def test_generators_are_reproducible():
    a1 = gd.overlapping(20, 50, 3, seed=42)
    a2 = gd.overlapping(20, 50, 3, seed=42)
    assert np.array_equal(a1[0], a2[0]) and np.array_equal(a1[1], a2[1])
    b1 = gd.random_uniform(20, 50, 3, 0.1, seed=42)
    b2 = gd.random_uniform(20, 50, 3, 0.1, seed=43)
    assert not np.array_equal(b1[0], b2[0])
