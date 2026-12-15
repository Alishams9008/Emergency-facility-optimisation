# Study 3: Mathematical optimization (LP relaxation and ILP)

Owner: Member 3. Status: core model, solvers, tests and experiment runner done; full experiment run and figures still to come.

## Files

| File | Contents |
|---|---|
| `generate_data.py` | Seeded instance generators (`random_uniform`, `overlapping`), hand-built instances with known answers (`plan_example`, `fano_plane`, `edge_case_instances`), `.npz` save/load in the shared `A, W, k` format |
| `tests.py` | Pytest suite (153 tests): ILP vs independent brute force on 40 random instances, LP >= optimum, known answers, edge cases, budget/duplicate/double-counting checks, time-limit status, `.npz` format |
| `experiments.py` | Runs experiments E1–E4 and writes raw CSVs plus `environment.json` to `results/` |
| `algorithms.py` | `evaluate` (shared objective), `build_model` (sparse LP/ILP model), `solve_lp` (upper bound), `solve_ilp` (HiGHS MILP with time limit, exact optimality proof, and a choice of formulation), `certified_upper_bound`, `solve` / `solve_bound` integration wrappers |

## Usage

Run from this directory:

```python
from generate_data import overlapping
from algorithms import solve_lp, solve_ilp

A, W, k, meta = overlapping(m=50, n=300, k=5, seed=0)
lp = solve_lp(A, W, k)                     # lp["upper_bound"], lp["n_fractional"]
ilp = solve_ilp(A, W, k, time_limit=10)    # ilp["objective"], ilp["status"], ilp["selected"]
```

ILP formulation: by default only the facility variables x are integer and the coverage variables y are continuous. With x binary the best y is already 0/1, so the optimum is identical, but the solver has fewer integer variables to branch on. `solve_ilp(..., y_integer=True)` gives the textbook model with x and y both binary (reported as `ILP_xy_binary`); experiment E5 compares the two.

ILP status values:

- `optimal`: a proven optimum. The ILP runs with `mip_rel_gap=0` (HiGHS's default 1e-4 would allow "optimal" up to 0.01% below the true optimum), and the solver's bound must be less than 1 above the objective, which with integer weights rules out any better solution.
- `gap_tolerance`: stopped at a nonzero gap tolerance without that proof (only when `mip_rel_gap > 0` is passed). Not an optimum.
- `time_limit`: the objective, if present, is only a feasible incumbent.

`ilp["upper_bound"]` is always the solver's own dual bound. For statements like "at least X% of optimal", use `certified_upper_bound(lp_bound, ilp_bound)`, the tighter of the two: at short time limits the ILP's bound can be far weaker than the LP bound. The LP never returns selected sites.

## Tests

```bash
python -m pytest tests.py -v
```

## Experiments

```bash
python experiments.py --quick          # pilot, about 40 s, writes to results/pilot/ (not committed)
python experiments.py                  # full run, writes to results/
python experiments.py --only E2 E3     # a subset
```

| ID | Question | Configuration | Output |
|---|---|---|---|
| E1 | Do ILP and LP agree with an independent brute force? | Hand-built and edge cases, plus m in {10, 12, 15}, k in {2, 3, 4}, 2 instance types, 5 seeds | `E1_validation.csv` |
| E2 | How tight is the LP bound, and how often does ILP prove optimality? | (m, n) in {(20, 100), (50, 300), (100, 500)}, k in {3, 5, 10}, random density 0.05 / 0.15 and overlapping, 5 seeds, 10 s ILP limit | `E2_bound_vs_objective.csv` |
| E3 | How do LP and ILP runtimes grow? | Overlapping, m in {50, 100, 200, 400}, n = 5m, k = 10, 3 seeds, 10 s ILP limit | `E3_scaling.csv` |
| E4 | What does a timeout look like (incumbent vs certified bound), and how much does it vary? | Overlapping, (m, n) in {(200, 1000), (400, 2000)}, k in {10, 20}, 3 seeds, ILP limits 1 s and 5 s, each ILP run 3 times (`run` column) | `E4_incumbent_vs_bound.csv` |
| E5 | Does the formulation matter (only x integer vs x and y integer)? | Dense random (d = 0.15), m in {50, 100}, k in {3, 5, 10}, plus overlapping m in {100, 200}, k = 10; 3 seeds; 10 s limit; same instances for both | `E5_formulation.csv` |

Each CSV has one row per (instance, algorithm): `experiment, instance_id, instance_type, seed, m, n, k, density, total_weight, algorithm, runtime_ms, build_ms, repeats, objective, status, upper_bound, certified_ub, mip_gap, node_count, n_fractional, time_limit_s, run`. Empty means not applicable.

- `runtime_ms` is solver time only; model construction is in `build_ms`. Solves under 100 ms are repeated 5 times and the median is kept (`repeats`).
- An ILP row with status `time_limit` holds a feasible incumbent, not an optimum; its `upper_bound` is the solver's certified dual bound.
- LP rows have no `objective`: an LP solution is a bound, not a placement.
- `certified_ub` = min(LP bound, ILP dual bound) for the instance (per ILP run in E4).
- `mip_gap` is HiGHS's raw value; compute gaps from `objective` and `upper_bound` instead.
- Instances are regenerated from `seed` and the parameters in `instance_id`, so they are not stored.

## Known-answer instances

| Instance | k | ILP | LP |
|---|---|---|---|
| Plan example (3 x 6) | 2 | 6 | 6 |
| Fano plane (7 x 7) | 2 | 5 | 6 (strict integrality gap) |

## Environment

Python 3.11+ with the packages in the root `requirements.txt` (developed with SciPy 1.18, NumPy 2.5).
