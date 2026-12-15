"""Tests for benchmark.py. Run from this directory:

    python -m pytest test_benchmark.py -v
"""

import csv
import textwrap

import numpy as np
import pytest

import benchmark as bm

A = np.array([[1, 1, 1, 1, 0, 0],
              [1, 1, 0, 0, 1, 0],
              [0, 0, 1, 1, 0, 1]], dtype=bool)
W = np.ones(6, dtype=np.int64)
K = 2  # optimum 6 with facilities {1, 2}


def feasible(name, func, kind="feasible"):
    return bm.Method(name, None, func, kind)


def rows_for(*methods):
    rows = [bm.run_method(m, m.function, A, W, K) for m in methods]
    bm.add_reference(rows, W)
    return {r["algorithm"]: r for r in rows}


# ---------------------------------------------------------------------------
# Validation of member answers
# ---------------------------------------------------------------------------

def test_valid_answer_is_rescored_and_ok():
    r = rows_for(feasible("good", lambda A, W, k: {"selected": [1, 2]}),
                 feasible("ex", lambda A, W, k: {"selected": [1, 2]},
                          kind="exact"))["good"]
    assert r["objective"] == 6 and r["validation"] == "ok"
    assert r["ratio"] == pytest.approx(1.0)


@pytest.mark.parametrize("answer,flag", [
    ({"selected": [0, 1, 2]}, "over_budget"),
    ({"selected": [1, 1]}, "duplicate_facilities"),
    ({"selected": [0, 7]}, "index_out_of_range"),
    ({"selected": [0, 1], "objective": 6}, "objective_mismatch"),
    ({"selected": [0.5, 1]}, "non_integer_indices"),
])
def test_invalid_answers_are_flagged(answer, flag):
    r = rows_for(feasible("bad", lambda A, W, k: answer))["bad"]
    assert flag in r["validation"]


def test_exception_in_member_code_does_not_stop_the_run():
    def broken(A, W, k):
        raise RuntimeError("boom")
    r = rows_for(feasible("broken", broken))["broken"]
    assert r["status"] == "error" and "boom" in r["validation"]


def test_non_dict_return_is_an_error():
    r = rows_for(feasible("odd", lambda A, W, k: [1, 2]))["odd"]
    assert r["status"] == "error"


def test_member_cannot_mutate_shared_instance():
    def vandal(A, W, k):
        A[:] = True
        W[:] = 100
        return {"selected": [0]}
    before = (A.copy(), W.copy())
    bm.run_method(feasible("vandal", vandal), vandal, A, W, K)
    assert np.array_equal(A, before[0]) and np.array_equal(W, before[1])


def test_timeout_without_incumbent_is_not_a_failure():
    r = rows_for(feasible("ilp", lambda A, W, k:
                          {"selected": None, "status": "time_limit"}))["ilp"]
    assert r["objective"] is None and r["validation"] == "ok"


# ---------------------------------------------------------------------------
# Reference value and cross-method checks
# ---------------------------------------------------------------------------

def test_certified_bound_used_when_no_optimum():
    lp = bm.Method("LP", None, lambda A, W, k: {"upper_bound": 6.5}, "bound")
    ilp = bm.Method("ILP", None, lambda A, W, k: {
        "selected": [0, 1], "status": "time_limit", "upper_bound": 7.0},
        "feasible")
    rows = rows_for(lp, ilp, feasible("g", lambda A, W, k:
                                      {"selected": [0, 2]}))
    g = rows["g"]
    assert g["reference_type"] == "certified_upper_bound"
    assert g["reference_value"] == 6.5          # tightest bound
    assert g["ratio"] == pytest.approx(5 / 6.5)  # {0, 2} covers 5
    assert g["ratio_is_lower_bound"] is True


def test_ilp_optimal_counts_as_proven_optimum():
    ilp = bm.Method("ILP", None, lambda A, W, k: {
        "selected": [1, 2], "status": "optimal"}, "feasible")
    g = rows_for(ilp, feasible("g", lambda A, W, k:
                               {"selected": [0, 1]}))["g"]
    assert g["reference_type"] == "proven_optimum"
    assert g["ratio"] == pytest.approx(5 / 6)


def test_disagreeing_optima_are_flagged():
    ex = feasible("Exhaustive", lambda A, W, k: {"selected": [1, 2]},
                  kind="exact")
    ilp = bm.Method("ILP", None, lambda A, W, k: {
        "selected": [0, 1], "status": "optimal"}, "feasible")
    rows = rows_for(ex, ilp)
    assert "proven_optima_disagree" in rows["ILP"]["validation"]


def test_answer_above_bound_is_flagged():
    lp = bm.Method("LP", None, lambda A, W, k: {"upper_bound": 5.0}, "bound")
    rows = rows_for(lp, feasible("g", lambda A, W, k: {"selected": [1, 2]}))
    assert "exceeds_reference" in rows["g"]["validation"]


def test_lp_below_optimum_is_flagged():
    ex = feasible("Exhaustive", lambda A, W, k: {"selected": [1, 2]},
                  kind="exact")
    lp = bm.Method("LP", None, lambda A, W, k: {"upper_bound": 5.0}, "bound")
    rows = rows_for(ex, lp)
    assert "bound_below_optimum" in rows["LP"]["validation"]


def test_zero_reference_gives_na_ratio():
    Wz = np.zeros(6, dtype=np.int64)
    m = feasible("g", lambda A, W, k: {"selected": [0]})
    ex = feasible("ex", lambda A, W, k: {"selected": [0]}, kind="exact")
    rows = [bm.run_method(x, x.function, A, Wz, K) for x in (m, ex)]
    bm.add_reference(rows, Wz)
    assert rows[0]["ratio"] is None and rows[0]["coverage_pct"] is None


def test_exhaustive_skipped_above_cap(monkeypatch):
    monkeypatch.setattr(bm, "EXHAUSTIVE_CAP", 2)
    ex = feasible("ex", lambda A, W, k: {"selected": [1, 2]}, kind="exact")
    r = bm.run_method(ex, ex.function, A, W, K)  # C(3, 2) = 3 > 2
    assert r["status"] == "skipped_too_large"


# ---------------------------------------------------------------------------
# Loading member code
# ---------------------------------------------------------------------------

def make_study(root, name, body):
    folder = root / name
    folder.mkdir()
    (folder / "helpers.py").write_text(f"TAG = {name!r}\n")
    (folder / "algorithms.py").write_text(textwrap.dedent(body))


def test_studies_with_same_module_names_do_not_clash(tmp_path, monkeypatch):
    monkeypatch.setattr(bm, "ROOT", tmp_path)
    body = """
        import helpers
        def solve_greedy(A, W, k):
            return {"selected": [0], "status": helpers.TAG}
    """
    make_study(tmp_path, "study_a", body)
    make_study(tmp_path, "study_b", body)
    a = bm.load_study_module("study_a")
    b = bm.load_study_module("study_b")
    assert a.solve_greedy(A, W, K)["status"] == "study_a"
    assert b.solve_greedy(A, W, K)["status"] == "study_b"


def test_missing_methods_are_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(bm, "ROOT", tmp_path)
    make_study(tmp_path, "study_a", """
        def solve_greedy(A, W, k):
            return {"selected": [0]}
    """)
    methods = [bm.Method("G", "study_a", "solve_greedy", "feasible"),
               bm.Method("L", "study_a", "solve_lazy", "feasible"),
               bm.Method("X", "study_missing", "solve", "feasible")]
    got = bm.resolve_methods(methods, ilp_time_limit=1)
    assert [m.name for m, _ in got] == ["G"]


def test_broken_member_import_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(bm, "ROOT", tmp_path)
    make_study(tmp_path, "study_a", "raise ImportError('not ready')\n")
    got = bm.resolve_methods(
        [bm.Method("G", "study_a", "solve_greedy", "feasible")], 1)
    assert got == []


# ---------------------------------------------------------------------------
# End to end with the real Study 3 solvers
# ---------------------------------------------------------------------------

def test_end_to_end_with_study3(tmp_path):
    inst = tmp_path / "inst"
    inst.mkdir()
    np.savez(inst / "plan_example.npz", A=A, W=W, k=K)
    (inst / "plan_example.json").write_text('{"seed": 7}')
    study3 = [m for m in bm.REGISTRY
              if m.study == "study_3_math_optimization"]
    methods = bm.resolve_methods(study3, ilp_time_limit=5)
    out = tmp_path / "out.csv"
    problems = bm.benchmark(list(bm.load_instances(inst)),
                            methods + [(bm.DUMMIES[1], bm.dummy_top_k)], out)
    assert problems == 0
    rows = {r["algorithm"]: r for r in csv.DictReader(open(out))}
    assert rows["ILP"]["objective"] == "6"
    assert rows["ILP"]["reference_type"] == "proven_optimum"
    assert float(rows["LP"]["upper_bound"]) >= 6
    assert rows["dummy_top_k"]["seed"] == "7"
    assert rows["dummy_top_k"]["objective"] == "5"  # greedy-like trap
