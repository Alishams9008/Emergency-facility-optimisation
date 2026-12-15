# Comparative evaluation (integrated benchmark)

Owner: Member 3. Runs every member's methods on the **same** graph-derived instances on **one** machine. This produces the integrated runtime-vs-quality figure and the cross-track comparison.

## What each member needs to provide

**Member 1** exports common instances to `instances/` as `<name>.npz` with keys:
- `A`: bool, shape `(m, n)`; `A[j, i]` is true if facility `j` covers centre `i`.
- `W`: int, shape `(n,)`.
- `k`: int.

An optional `<name>.json` next to it can hold the seed and graph parameters.

**Members 1 and 2** add these functions to their own `algorithms.py`. All take `(A, W, k)` and return a dict:

| Method | File | Function |
|---|---|---|
| Exhaustive | `study_1_graph_exact/algorithms.py` | `solve_exhaustive(A, W, k)` |
| Greedy | `study_2_greedy_hybrid/algorithms.py` | `solve_greedy(A, W, k)` |
| Lazy Greedy | `study_2_greedy_hybrid/algorithms.py` | `solve_lazy_greedy(A, W, k)` |
| LG-LS | `study_2_greedy_hybrid/algorithms.py` | `solve_lg_ls(A, W, k)` |
| ILP / LP | `study_3_math_optimization/algorithms.py` | `solve`, `solve_bound` (done) |

The returned dict must contain `"selected"` (zero-based facility indices). It may also contain `"objective"`, `"status"`, `"upper_bound"` and `"marginal_evaluations"` (Greedy and Lazy Greedy should report this). Use `None` for anything not applicable.

If you would rather use different function names, edit `REGISTRY` in `benchmark.py`. A method whose file or function doesn't exist yet is skipped with a notice, so the benchmark runs with whatever is available.

## Running

```bash
python benchmark.py                 # real run: instances/*.npz -> results/
python benchmark.py --demo          # pipeline check with placeholder methods -> results/demo/ (not committed)
python benchmark.py --figure-only   # redraw the figure from results/benchmark.csv
python -m pytest test_benchmark.py -v
```

Options: `--ilp-time-limit 10` (seconds), `--exhaustive-cap 2000000` (exhaustive search is skipped when C(m, k) exceeds this and recorded as `skipped_too_large`).

## How the comparison is kept fair

- **Same timing for everyone:** the benchmark times every call itself with `perf_counter`. Calls under 100 ms are repeated up to 5 times and the median is kept. Self-reported runtimes are ignored.
- **Same scoring for everyone:** every answer is re-scored with one shared evaluator and checked. The `validation` column flags:
  - `over_budget`, `duplicate_facilities`, `index_out_of_range`, `non_integer_indices`, `objective_mismatch` (the reported objective differs from the recomputed one);
  - `exceeds_reference` (beats a proven optimum or a certified bound, which means a bug), `proven_optima_disagree` (Exhaustive and ILP disagree), `bound_below_optimum` (LP below a proven optimum).
- **Member code can't affect other methods:** each method gets its own copy of the instance, and a crash is recorded as `status = error` without stopping the run.
- **Reference value per instance:**
  - a proven optimum (Exhaustive, or ILP with status `optimal`) gives `reference_type = proven_optimum`;
  - otherwise the tightest certified bound min(LP, ILP bound) gives `reference_type = certified_upper_bound`. Then `ratio` is only a **lower bound** on the true approximation ratio (`ratio_is_lower_bound = True`), and the figure shows those points hollow.
- **Undefined ratios:** a ratio with a zero reference is left empty (N/A).

## Output

`results/benchmark.csv` has one row per (instance, method):

```
instance_id, seed, m, n, k, total_weight, algorithm, kind, runtime_ms, repeats, objective, reported_objective, status, upper_bound, marginal_evaluations, n_selected, reference_type, reference_value, ratio, ratio_is_lower_bound, coverage_pct, validation
```

Also written: `results/environment.json` (machine, versions, commit) and `results/fig_runtime_vs_quality.pdf/.png`. The LP appears in the CSV as a bound but is not plotted, because it is not a placement.

Demo output uses generated instances and the placeholder methods `dummy_random` and `dummy_top_k`. Never use it in the report.
