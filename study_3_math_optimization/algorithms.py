"""LP relaxation and ILP for weighted Maximum Coverage (Study 3).

Model (variables z = [x_0..x_{m-1}, y_0..y_{n-1}]):

    maximise   sum_i W_i * y_i
    subject to sum_j x_j <= k                       (budget)
               y_i - sum_j A[j, i] * x_j <= 0       (coverage, for every i)
               0 <= x_j, y_i <= 1
               x binary (ILP) or continuous (LP relaxation)
               y binary or continuous (ILP formulation choice, see below)

Only x needs integrality. Once x is binary, the best y_i is
min(1, sum_j A[j, i] x_j), which is already 0 or 1, so declaring y
continuous gives exactly the same optimum. It is the default because it
gives the solver fewer integer variables to branch on (experiment E5
compares both formulations). ``y_integer=True`` gives the textbook
formulation with x and y both binary.

SciPy minimises, so the objective vector is c = [0]*m + [-W].

Both solvers use the same model from ``build_model``. The ILP's selected
facilities are always re-scored with ``evaluate`` rather than trusting the
solver's floating-point y values.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from generate_data import validate_instance

# Tolerance used to decide whether an LP value x_j is fractional.
FRACTIONAL_TOL = 1e-6

# scipy.optimize.milp status codes -> labels used in the CSV results.
MILP_STATUS = {
    0: "optimal",
    1: "time_limit",   # iteration or time limit reached
    2: "infeasible",   # impossible here: x = 0 is always feasible
    3: "unbounded",    # impossible here: all variables are bounded
    4: "error",
}

# scipy.optimize.linprog status codes -> labels.
LINPROG_STATUS = {
    0: "optimal",
    1: "iteration_limit",
    2: "infeasible",
    3: "unbounded",
    4: "numerical_error",
}


# ---------------------------------------------------------------------------
# Shared objective evaluator
# ---------------------------------------------------------------------------

def evaluate(A, W, selected) -> int:
    """Total population covered by ``selected``, counting each centre once.

    Raises ValueError on duplicate or out-of-range facility indices.
    """
    A = np.asarray(A, dtype=bool)
    W = np.asarray(W)
    selected = np.asarray(selected, dtype=np.int64).ravel()
    m = A.shape[0]
    if selected.size and (selected.min() < 0 or selected.max() >= m):
        raise ValueError(f"facility index out of range 0..{m - 1}")
    if np.unique(selected).size != selected.size:
        raise ValueError("selection contains duplicate facilities")
    if selected.size == 0:
        return 0
    covered = A[selected].any(axis=0)
    return int(W[covered].sum())


# ---------------------------------------------------------------------------
# Model construction (shared by LP and ILP)
# ---------------------------------------------------------------------------

@dataclass
class CoverageModel:
    """Sparse constraint model ``A_ub @ z <= b_ub`` with objective ``c``."""
    c: np.ndarray            # shape (m + n,)
    A_ub: sparse.csr_array   # shape (n + 1, m + n)
    b_ub: np.ndarray         # shape (n + 1,)
    m: int
    n: int
    build_ms: float


def build_model(A, W, k) -> CoverageModel:
    """Build the shared LP/ILP model in O(m + n + nnz(A)) time and memory.

    Row 0 is the budget constraint; rows 1..n are coverage constraints.
    """
    t0 = time.perf_counter()
    A = np.asarray(A, dtype=bool)
    W = np.asarray(W, dtype=np.float64)
    m, n = A.shape

    c = np.concatenate([np.zeros(m), -W])

    budget_row = sparse.hstack([
        sparse.csr_array(np.ones((1, m))),
        sparse.csr_array((1, n)),
    ])
    coverage_rows = sparse.hstack([
        -sparse.csr_array(A.T, dtype=np.float64),  # -A[j, i] * x_j
        sparse.eye_array(n, format="csr"),         # + y_i
    ])
    A_ub = sparse.vstack([budget_row, coverage_rows], format="csr")
    b_ub = np.concatenate([[float(k)], np.zeros(n)])

    build_ms = (time.perf_counter() - t0) * 1000.0
    return CoverageModel(c=c, A_ub=A_ub, b_ub=b_ub, m=m, n=n,
                         build_ms=build_ms)


def _empty_problem(model: CoverageModel) -> bool:
    """True if there are no variables, which the solvers reject."""
    return model.m + model.n == 0


# ---------------------------------------------------------------------------
# LP relaxation
# ---------------------------------------------------------------------------

def solve_lp(A, W, k) -> dict:
    """Solve the LP relaxation (0 <= x, y <= 1, continuous).

    Returns an upper bound on the optimal coverage and the fractional x.
    It never returns selected facilities: an LP solution is not a feasible
    placement.
    """
    validate_instance(A, W, k)
    model = build_model(A, W, k)

    if _empty_problem(model):
        return _lp_result(model, status="optimal", upper_bound=0.0,
                          x=np.zeros(0), runtime_ms=0.0)

    t0 = time.perf_counter()
    res = linprog(model.c, A_ub=model.A_ub, b_ub=model.b_ub,
                  bounds=(0, 1), method="highs")
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    status = LINPROG_STATUS.get(res.status, f"unknown_{res.status}")
    if res.status == 0:
        upper_bound = float(-res.fun) + 0.0  # "+ 0.0" turns -0.0 into 0.0
        x = np.clip(res.x[:model.m], 0.0, 1.0)
    else:
        upper_bound, x = None, None
    return _lp_result(model, status, upper_bound, x, runtime_ms)


def _lp_result(model, status, upper_bound, x, runtime_ms) -> dict:
    if x is None:
        n_fractional = None
    else:
        n_fractional = int(np.sum((x > FRACTIONAL_TOL)
                                  & (x < 1.0 - FRACTIONAL_TOL)))
    return {
        "algorithm": "LP",
        "status": status,
        "upper_bound": upper_bound,
        "x_fractional": x,
        "n_fractional": n_fractional,
        "selected": None,      # never a feasible placement
        "objective": None,
        "runtime_ms": runtime_ms,
        "build_ms": model.build_ms,
        "marginal_evaluations": None,
    }


# ---------------------------------------------------------------------------
# Integer linear program
# ---------------------------------------------------------------------------

def solve_ilp(A, W, k, time_limit: float | None = 10.0,
              mip_rel_gap: float = 0.0, y_integer: bool = False) -> dict:
    """Solve the ILP with SciPy's HiGHS MILP solver.

    status:
      "optimal"       -> ``objective`` is a proven optimum: the solver's
                         dual bound is less than 1 above it, and with
                         integer weights no better integer value exists.
      "gap_tolerance" -> the solver stopped at its relative gap tolerance
                         but the bound is still >= 1 above the objective.
                         Not a proven optimum (only possible when
                         ``mip_rel_gap`` > 0).
      "time_limit"    -> ``objective`` (if not None) is a feasible
                         incumbent only.
    ``upper_bound`` is always the solver's own dual bound, never replaced
    by the objective. HiGHS's default relative gap (1e-4) would let it
    report "optimal" up to 0.01% below the optimum, so the default here
    is ``mip_rel_gap=0``.
    ``y_integer`` selects the formulation: False (default) makes only x
    integer, True makes x and y integer. Both have the same optimum.
    The objective is recomputed with ``evaluate`` from the selected sites.
    """
    validate_instance(A, W, k)
    A = np.asarray(A, dtype=bool)
    model = build_model(A, W, k)

    if _empty_problem(model):
        return _ilp_result(model, "optimal", np.zeros(0, dtype=np.int64),
                           0, 0.0, 0.0, 0.0, 0)

    options = {"disp": False, "mip_rel_gap": float(mip_rel_gap)}
    if time_limit is not None:
        options["time_limit"] = float(time_limit)

    t0 = time.perf_counter()
    res = milp(
        c=model.c,
        constraints=LinearConstraint(model.A_ub, -np.inf, model.b_ub),
        integrality=_integrality(model, y_integer),
        bounds=Bounds(0, 1),
        options=options,
    )
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    status = MILP_STATUS.get(res.status, f"unknown_{res.status}")

    if res.x is None:
        selected, objective = None, None
    else:
        selected = np.flatnonzero(res.x[:model.m] > 0.5).astype(np.int64)
        if selected.size > k:
            raise RuntimeError(f"ILP selected {selected.size} > k={k} sites")
        objective = evaluate(A, W, selected)

    dual_bound = getattr(res, "mip_dual_bound", None)
    if dual_bound is None or not np.isfinite(dual_bound):
        upper_bound = None
    else:
        upper_bound = float(-dual_bound) + 0.0
    if (upper_bound is None and res.status == 0
            and not _integrality(model, y_integer).any()):
        # No integer variables (m = 0 with continuous y): HiGHS solves a
        # plain LP and reports no MIP bound, but the LP optimum is exact.
        upper_bound = float(-res.fun) + 0.0

    if status == "optimal" and not is_proven_optimal(W, objective,
                                                     upper_bound):
        status = "gap_tolerance"

    return _ilp_result(model, status, selected, objective, upper_bound,
                       runtime_ms, getattr(res, "mip_gap", None),
                       getattr(res, "mip_node_count", None),
                       algorithm="ILP_xy_binary" if y_integer else "ILP")


def _integrality(model, y_integer: bool) -> np.ndarray:
    """1 marks an integer variable for milp; x is always integer."""
    integ = np.ones(model.m + model.n)
    if not y_integer:
        integ[model.m:] = 0
    return integ


def is_proven_optimal(W, objective, upper_bound) -> bool:
    """True if ``objective`` is certified optimal by ``upper_bound``.

    With integer weights every feasible value is an integer, so a bound less
    than 1 above the objective proves that no better solution exists. The
    small slack absorbs floating-point noise in the solver's bound.
    """
    if objective is None or upper_bound is None:
        return False
    W = np.asarray(W)
    if np.issubdtype(W.dtype, np.integer):
        return upper_bound - objective < 1.0 - 1e-6
    return upper_bound - objective <= 1e-9 * max(1.0, abs(objective))


def certified_upper_bound(*bounds):
    """Tightest available upper bound: the minimum of the non-None bounds.

    Use it with the LP bound and the ILP dual bound: at a short time limit
    the ILP's own bound can be far weaker than the LP bound.
    """
    valid = [float(b) for b in bounds if b is not None]
    return min(valid) if valid else None


def _ilp_result(model, status, selected, objective, upper_bound, runtime_ms,
                mip_gap, node_count, algorithm="ILP") -> dict:
    return {
        "algorithm": algorithm,
        "status": status,
        "selected": selected,
        "objective": objective,
        "upper_bound": upper_bound,
        "mip_gap": None if mip_gap is None else float(mip_gap),
        "node_count": None if node_count is None else int(node_count),
        "runtime_ms": runtime_ms,
        "build_ms": model.build_ms,
        "marginal_evaluations": None,
    }


# ---------------------------------------------------------------------------
# Wrappers for the integrated benchmark (project plan, section 14)
# ---------------------------------------------------------------------------

def solve(A, W, k, time_limit: float | None = 10.0) -> dict:
    """Integration entry point for the feasible method of this track (ILP)."""
    return solve_ilp(A, W, k, time_limit=time_limit)


def solve_bound(A, W, k) -> dict:
    """Integration entry point for the LP upper bound."""
    return solve_lp(A, W, k)
