# Study 3: Mathematical optimization (LP relaxation and ILP)

Owner: Member 3. Status: core model, solvers and tests done; experiments and figures still to come.

## Files

| File | Contents |
|---|---|
| `generate_data.py` | Seeded instance generators (`random_uniform`, `overlapping`), hand-built instances with known answers (`plan_example`, `fano_plane`, `edge_case_instances`), `.npz` save/load in the shared `A, W, k` format |
| `tests.py` | Pytest suite (153 tests): ILP vs independent brute force on 40 random instances, LP >= optimum, known answers, edge cases, budget/duplicate/double-counting checks, time-limit status, `.npz` format |
| `algorithms.py` | `evaluate` (shared objective), `build_model` (sparse LP/ILP model), `solve_lp` (upper bound), `solve_ilp` (HiGHS MILP with time limit and status), `solve` / `solve_bound` integration wrappers |

## Usage

Run from this directory:

```python
from generate_data import overlapping
from algorithms import solve_lp, solve_ilp

A, W, k, meta = overlapping(m=50, n=300, k=5, seed=0)
lp = solve_lp(A, W, k)                     # lp["upper_bound"], lp["n_fractional"]
ilp = solve_ilp(A, W, k, time_limit=10)    # ilp["objective"], ilp["status"], ilp["selected"]
```

`ilp["status"] == "optimal"` means the objective is a proven optimum. `"time_limit"` means the objective is only a feasible incumbent, and `ilp["upper_bound"]` is the solver's certified bound. The LP never returns selected sites.

## Tests

```bash
python -m pytest tests.py -v
```

## Known-answer instances

| Instance | k | ILP | LP |
|---|---|---|---|
| Plan example (3 x 6) | 2 | 6 | 6 |
| Fano plane (7 x 7) | 2 | 5 | 6 (strict integrality gap) |

## Environment

Python 3.11+ with the packages in the root `requirements.txt` (developed with SciPy 1.18, NumPy 2.5).
