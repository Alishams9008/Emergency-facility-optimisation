# Study 2: Greedy and hybrid approximation (Greedy, Lazy Greedy, LG-LS)

Owner: Member 2. Status: algorithms, tests, experiments (E1–E3) and figures done. The cross-track comparison is pending Member 1's graph-derived instances.

## Files

| File | Contents |
|---|---|
| `algorithms.py` | `evaluate` (shared objective), `greedy`, `lazy_greedy` (heap-based), `local_search` (best-improvement swaps with coverage counts), `lg_ls` (hybrid), `swap_delta`, `brute_force_optimum` (independent validation only), and the benchmark wrappers `solve_greedy`, `solve_lazy_greedy`, `solve_lg_ls` |
| `generate_data.py` | Seeded generators (`random_uniform`, `overlapping`, `tie_heavy`), hand-built instances with known answers (`plan_example`, `greedy_trap`), edge cases, `.npz` save/load in the shared `A, W, k` format |
| `tests.py` | Pytest suite (202 tests) |
| `experiments.py` | Experiments E1–E3, writing raw CSVs and `environment.json` to `results/` |
| `figures.py` | Figures in `results/figures/` (PDF + 300 dpi PNG) from the raw CSVs; prints the caption numbers (`python figures.py > results/figures/caption_numbers.txt` saves them) |

`algorithms.py` imports only NumPy and the standard library, so `comparative_evaluation/benchmark.py` can load it next to the other studies.

## Usage

Run from this directory:

```python
from generate_data import overlapping
from algorithms import greedy, lazy_greedy, lg_ls

A, W, k, meta = overlapping(m=50, n=300, k=5, seed=0)
g = greedy(A, W, k)          # g["selected"], g["objective"], g["marginal_evaluations"]
lz = lazy_greedy(A, W, k)    # same selection as greedy, fewer evaluations
h = lg_ls(A, W, k)           # h["initial_objective"], h["swaps"], h["trace"]
```

Integration format (`solve_greedy`, `solve_lazy_greedy`, `solve_lg_ls`): each takes `(A, W, k)` and returns `selected` (Python ints), `objective`, `status = "ok"`, `upper_bound = None` and `marginal_evaluations`. For LG-LS, `marginal_evaluations` counts only the Lazy Greedy phase; the local-search work is in `swap_evaluations`, with `initial_objective` and `swaps_accepted`.

## Design decisions

- **One evaluator, one count.** Both greedy methods compute a marginal gain with the same function, and each call counts as one marginal-gain evaluation, including the m evaluations of the first round. Conventional Greedy therefore uses exactly m + (m − 1) + … evaluations.
- **Tie-breaking.** The lowest facility index wins. Lazy Greedy's heap key is `(-gain, index)` and a facility is only selected when its gain is fresh (computed in the current round). The fresh top entry is then the largest current gain with the lowest index, which is Conventional Greedy's choice. This works because adding facilities never uncovers a centre, so an old gain is an upper bound on the current one.
- **Early stop.** Both greedy methods stop when the best gain is 0. Then no uncovered centre with positive weight can be reached by any facility, so the solution is already optimal; it may use fewer than k facilities.
- **Local search.** Best-improvement single swaps (remove p in S, add q not in S), accepted only if strictly improving; ties go to the lowest p, then the lowest q. It stops at a local optimum or after L = 10 accepted swaps. A count `cnt[i]` of selected facilities covering each centre makes a swap O(n): removing p loses centres with `cnt == 1` that p covers, and q gains centres with `cnt == 0` or covered only by p.
- **Guarantee.** Local search only accepts improvements, so f(LG-LS) ≥ f(Lazy Greedy) = f(Greedy) ≥ (1 − 1/e) f(OPT).

| Method | Time | Extra space |
|---|---|---|
| Conventional Greedy | O(kmn) | O(mn) weighted copy of A, O(n) |
| Lazy Greedy | O(km(n + log m)) worst case | O(mn) + O(m) heap |
| Local search (one iteration) | O(k(m − k)n) | O((m − k)n) |
| LG-LS | O(km(n + log m) + L·k(m − k)n) | as above |

## Tests

```bash
python -m pytest tests.py -v
```

The suite checks the plan's mandatory checks (section 19) that apply to this track:

- Greedy and Lazy Greedy select the same facilities, in the same order, on 275 instances, including tie-heavy and all-ones-weight instances.
- Lazy Greedy never uses more evaluations than Greedy.
- LG-LS ≥ Lazy Greedy, and its trace increases strictly.
- Every method ≤ the brute-force optimum and ≥ (1 − 1/e) of it.
- The O(n) swap delta equals a full recompute for every swap.
- The local-search result is a true 1-swap local optimum.
- Known answers on the hand-built instances and edge cases.
- Budget, no duplicates, no double counting, empty rows and columns, k = 0, k ≥ m.
- Inputs are not modified, and the wrapper output matches the benchmark's format.

## Experiments

```bash
python experiments.py --quick          # pilot, < 1 s, writes to results/pilot/ (not committed)
python experiments.py                  # full run, about 25 s, writes to results/
python experiments.py --only E1        # a subset
python figures.py > results/figures/caption_numbers.txt   # figures + caption numbers
```

| ID | Question | Configuration | Output |
|---|---|---|---|
| E1 | How close are the methods to the optimum? (RQ2, RQ4) | m in {10, 15, 20}, n = 100, k in {3, 4, 5}, random (density 0.1) and overlapping, 20 seeds, plus the 2 hand-built instances; optimum by brute force | `E1_quality.csv` |
| E2 | How many evaluations does lazy evaluation save? (RQ3) | m in {20, 50, 100}, n in {100, 500}, k in {3, 5, 10}, random (density 0.05) and overlapping, 5 seeds | `E2_lazy.csv` |
| E3 | What does local search add, and at what cost? (RQ4, RQ5) | Same 180 instances as E2. Also `LS_phase` (local search alone, from the Lazy Greedy solution) and `LG-LS_L100` (swap cap 100 instead of 10) | `E3_local_search.csv` |

Each CSV has one row per (instance, algorithm): `experiment, instance_id, instance_type, seed, m, n, k, density, total_weight, algorithm, runtime_ms, repeats, objective, coverage_pct, optimum, ratio, marginal_evaluations, swap_evaluations, swaps_accepted, hit_swap_cap, initial_objective, improvement, improvement_pp, same_selection_as_greedy, n_selected, selected, trace`. Empty means not applicable. Instances are regenerated from `instance_type`, the size parameters and `seed`.

Timing: `time.perf_counter` around each call; calls under 100 ms are repeated up to 5 times and the median is kept. Nothing is printed inside a timed region. Generation and brute force are not timed. All runtimes are sub-10 ms, so differences of a few tenths of a millisecond are within timing noise. `results/environment.json` records the machine and versions (Windows, Python 3.11.5, NumPy 1.26.4). Do not compare these runtimes with Study 3's, which ran on a different machine; cross-track speed claims come only from the integrated benchmark.

## Results (measured)

**E1, quality (Figure 1).** Over 360 random and overlapping instances:

- Greedy (= Lazy Greedy) found the optimum on 71.9%; its worst case was 93.5% of optimum, mean 99.41%.
- LG-LS found the optimum on 88.9%; worst case 93.7%, mean 99.79%.
- Local search improved 68 instances. 40 stayed below the optimum: they are at a 1-swap local optimum, so local search is not exact.
- On the hand-built instances Greedy reaches 83.3% (plan example) and 80.0% (greedy trap, t = 10); one swap brings LG-LS to the optimum on both.
- Every result is far above the 63.2% worst-case guarantee.

**E2, lazy evaluation (Figure 2a).**

- Lazy Greedy selected the same facilities as Greedy on all 180 instances.
- It saved a median 57–60% of the marginal-gain evaluations at k = 3 and 66–76% at k = 10. The saving grows with k and m.
- Median runtime speedup: 1.6× (m = 20, k = 3) to 3.1× (m = 100, k = 10).

**E3, local search (Figures 2b, 3).**

- LG-LS improved 42 of 90 overlapping instances (median gain among those 1.36 percentage points of coverage, max 5.81 pp) and 11 of 90 random instances (median 0.50 pp, max 2.21 pp).
- Gains are largest for larger m and k on overlapping instances.
- At most 7 swaps were accepted; the cap of 10 never bound, and raising it to 100 changed no result.
- LG-LS took a median 2.1× the Lazy Greedy runtime (all under 9 ms).

## Reproducibility

- Seeds: E1 uses seeds 0–19, E2/E3 seeds 0–4; every row records its seed.
- `environment.json` records the commit the run started from. The Study 2 files were not yet committed at run time, hence `git_dirty: true`.
