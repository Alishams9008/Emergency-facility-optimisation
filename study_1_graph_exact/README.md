# Study 1: Graph modelling and exact search (Dijkstra, recursive exhaustive search)

Owner: Maryam Irfan. Status: algorithms, tests, experiments (E1, E2), figures and benchmark-instance export done.

## Files

| File | Contents |
|---|---|
| `generate_data.py` | Seeded synthetic cities (`make_city`: random geometric road graph, travel times, populations, ~20% candidate sites; islands joined by default), `connect_components`, `to_adjacency`, `.npz` save/load in the shared `A, W, k` format |
| `algorithms.py` | `dijkstra` (binary heap), `candidate_distances`, `threshold_from_percentile`, `coverage_matrix`, `build_instance`, `evaluate`, `exhaustive_search` (recursive take/skip with pruning), and the benchmark wrapper `solve_exhaustive` |
| `tests.py` | Pytest suite (95 tests) |
| `experiments.py` | E1 (preprocessing scaling) and E2 (exhaustive-search scaling), raw CSVs and `environment.json` in `results/`; `--export` writes the common benchmark instances |
| `figures.py` | Figures in `results/figures/` (PDF + 300 dpi PNG) and the numbers for the captions |

`algorithms.py` imports only NumPy and the standard library, so `comparative_evaluation/benchmark.py` can load it next to the other studies.

## Usage

Run from this directory:

```bash
python -m pytest tests.py -v                              # correctness tests
python experiments.py --quick                             # pilot -> results/pilot/ (not committed)
python experiments.py                                     # E1 + E2 -> results/  (a few seconds)
python figures.py > results/figures/caption_numbers.txt   # figures + caption numbers
python experiments.py --export                            # -> ../comparative_evaluation/instances/
```

```python
import generate_data as gd
from algorithms import build_instance, exhaustive_search

city = gd.make_city(V=100, density="sparse", seed=0)
A, W, k, T, D = build_instance(city, k=4)   # A: (m, n) bool, T: response time
best = exhaustive_search(A, W, k)           # best["selected"], ["objective"], ["combinations"]
```

## Design decisions

- **City model.** A random geometric graph in the unit square: nearby locations get a road. Travel time = road length × 60 min × a congestion factor in [1, 1.5). Two densities: about 4 ("sparse") and 8 ("dense") roads per node before border effects. Populations are integers in [100, 5000]. Candidates are a random 20% of the nodes; every node is a demand centre (n = V).
- **Connected cities.** At these densities the raw graph often falls apart into islands. A real road network is connected, so the islands are joined with the shortest extra roads (c islands → c − 1 roads). `connect=False` keeps the islands; the tests use it to check that unreachable centres are never covered.
- **Dijkstra.** Our own binary-heap implementation with lazy deletion (outdated heap entries are skipped), O((V + E) log V) per source; unreachable nodes get `inf`. Run once per candidate, so preprocessing is O(m (V + E) log V + mn).
- **Response time T.** The 15th percentile of all finite facility-to-centre travel times, so each facility reaches about 15% of the city whatever its size. With a fixed T, large cities would be trivially easy or small ones impossible.
- **Exhaustive search.** For each facility, branch "take" then "skip"; score a set when it has k facilities; prune when too few facilities remain. Visits exactly C(m, k) sets (recurrence C(m, k) = C(m−1, k−1) + C(m−1, k)). A per-centre count is updated in O(n) on the way down and undone on backtracking. Ties: the lexicographically first best set. Only sets of size exactly min(k, m) are needed, because adding a facility never lowers coverage.

| Method | Time | Extra space |
|---|---|---|
| Dijkstra (one source) | O((V + E) log V) | O(V + E) heap and distances |
| Preprocessing (all candidates + matrix) | O(m (V + E) log V + mn) | O(mn) distance and coverage matrices |
| Recursive exhaustive search | O(C(m, k) · k · n) | O(n) counts + O(m) recursion depth |

## Tests

```bash
python -m pytest tests.py -v
```

Checks from the plan's section 19 for this track:

- Dijkstra gives the same distances as NetworkX on 36 generated graphs (connected and with islands) plus a hand-checked graph.
- Unreachable centres (disconnected graphs) are never covered, however large T is.
- Exhaustive search equals an independent `itertools.combinations` brute force on 60 random and graph-derived instances; the plan's 3 × 6 example gives 6.
- The number of sets scored equals C(m, k).
- Budget, no duplicates, no double counting, empty coverage rows and columns, k = 0, k > m, invalid inputs, inputs not modified, the wrapper format.
- The generator is reproducible from its seed, and exported instances load back unchanged.

Exhaustive search vs a proven-optimal ILP is checked in the integrated benchmark.

## Experiments

| ID | Question | Configuration | Output |
|---|---|---|---|
| E1 | How does preprocessing scale with graph size and density? | V ∈ {50, 100, 200, 400}, sparse and dense, 3 seeds (m = V/5) | `E1_preprocessing.csv` |
| E2 | How does exact search cost grow with the candidate count? (RQ1) | m ∈ {10, 15, 20, 25} (V = 5m), k ∈ {3, 4}, sparse, 5 seeds | `E2_exhaustive.csv` |

Timing: `time.perf_counter` around each call; calls under 100 ms are repeated up to 5 times and the median is kept. Graph generation is not timed. `results/environment.json` records the machine, versions and git commit.

## Results (measured)

Measured on one Windows 11 laptop (Intel, Python 3.12.10, NumPy 2.5.3, NetworkX 3.6.1); see `results/environment.json`. Numbers are from `results/figures/caption_numbers.txt` and the raw CSVs.

**Validation.** All 95 tests pass: our Dijkstra matches NetworkX on every node of 36 generated cities, and exhaustive search matches an independent `itertools` brute force on 61 instances.

**E1, preprocessing (Figure 3).** Median over 3 seeds:

| V | m | Sparse (ms) | Dense (ms) |
|---|---|---|---|
| 50 | 10 | 0.55 | 0.79 |
| 100 | 20 | 2.16 | 2.99 |
| 200 | 40 | 7.66 | 13.54 |
| 400 | 80 | 37.82 | 55.06 |

- Time grows roughly as V² (log–log slope 2.01 sparse, 2.05 dense), because the number of Dijkstra runs m = V/5 grows with V.
- Dense graphs have 1.6–2.0× the roads and take 1.4–1.8× as long.
- Under 60 ms even at V = 400, so preprocessing is negligible next to exact search.

**E2, exhaustive search (Figure 2), RQ1.**

- The number of sets scored equals C(m, k) exactly in all 40 runs.
- Time per set is almost constant: 5.1–7.8 µs (median 6.0 µs), so runtime is proportional to C(m, k). It rises from 0.72 ms (m = 10, k = 3) to 79.9 ms (m = 25, k = 4).
- Raising k from 3 to 4 multiplies the runtime by 1.7–5.2×, close to C(m, 4)/C(m, 3) = (m − 3)/4.
- The optimum covers a median 56–74% of the population, depending on m and k.
- Extrapolated at 6.0 µs per set: C(80, 10) ≈ 1.6 × 10¹² sets would take about 114 days, and C(100, 10) ≈ 1.7 × 10¹³ about 3.3 years. These are estimates, not measurements.

**Figure 1.** For V = 100 (seed 0), k = 4 and T = 23.4 min, the optimal sites cover 182,332 of 254,482 people (71.6%).

## Common benchmark instances

`python experiments.py --export` writes 6 instances to `comparative_evaluation/instances/` (`.npz` with `A, W, k` plus a `.json` with the seed, graph parameters, T and the candidate nodes):

| Name | m | n | k | C(m, k) |
|---|---|---|---|---|
| `graph_V50_sparse_m10_k3_s100` | 10 | 50 | 3 | 120 |
| `graph_V75_sparse_m15_k3_s101` | 15 | 75 | 3 | 455 |
| `graph_V100_sparse_m20_k4_s102` | 20 | 100 | 4 | 4,845 |
| `graph_V100_dense_m20_k4_s103` | 20 | 100 | 4 | 4,845 |
| `graph_V300_sparse_m60_k5_s104` | 60 | 300 | 5 | 5,461,512 |
| `graph_V400_dense_m80_k10_s105` | 80 | 400 | 10 | ≈ 1.6 × 10¹² |

The first four are small enough for exhaustive search to certify the optimum. The last two exceed the benchmark's default exhaustive cap (2,000,000 sets), so they are compared against the ILP or the LP bound.

## Reproducibility

- Seeds: E1 uses seeds 0–2, E2 seeds 0–4, the exported instances seeds 100–105; every CSV row records its seed.
- Requirements: see the repository's `requirements.txt` (NumPy, NetworkX, Matplotlib, pandas, pytest).
