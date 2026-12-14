# Emergency Facility Placement Optimization

**A Hybrid Lazy Greedy and Local Search Framework for Emergency Facility Placement: Comparative Analysis of Exact and Approximation Algorithms**

Design and Analysis of Algorithms (DAA) | End-Semester Research Project | BS Computer Science, NUST SEECS

## Overview

This project investigates the placement of emergency response facilities under limited resources. Given a set of population centres, candidate facility locations, and a fixed facility budget, the objective is to maximize the population that can be reached within a predefined response-time threshold.

The problem is formulated as the weighted Maximum Coverage Problem, an NP-hard combinatorial optimization problem. The study compares exact and approximation methods in terms of computational efficiency, solution quality, and scalability. Its central experimental contribution is the evaluation of a hybrid Lazy Greedy and Local Search (LG-LS) framework.

The project is research-oriented rather than a full software application. Experiments use reproducible synthetic road networks and coverage instances.

## Research objectives

- Model facility accessibility using weighted graphs and shortest paths.
- Compare exact and approximation methods for maximum coverage.
- Evaluate whether lazy evaluation reduces redundant marginal-gain calculations.
- Investigate whether local search improves coverage sufficiently to justify its computational cost.
- Establish optimal reference solutions and upper bounds through mathematical programming.
- Analyse algorithm correctness, time and space complexity, and empirical performance.

## Algorithms

| Algorithm | Role |
| --- | --- |
| Dijkstra | Compute shortest travel times and construct coverage matrices |
| Recursive Exhaustive Search | Establish exact optima on small instances |
| Conventional Greedy | Baseline approximation method |
| Lazy Greedy | Reduce redundant marginal-gain evaluations using a priority queue |
| Hybrid LG-LS | Improve the initial Lazy Greedy solution through beneficial facility exchanges |
| Linear Programming (LP) Relaxation | Establish upper bounds on optimal coverage |
| Integer Linear Programming (ILP) | Compute exact solutions when optimality is certified |

## Mathematical formulation

Let $m$ be the number of candidate facilities, $n$ the number of population centres, $k$ the facility budget, and $T$ the response-time threshold. Let $w_i$ be the population weight of centre $i$, and let $a_{ij}=1$ when facility $j$ can reach centre $i$ within $T$, and zero otherwise.

The objective is

$$
\max \sum_{i=1}^{n} w_i y_i
$$

subject to

$$
\sum_{j=1}^{m} x_j \le k
$$

$$
y_i \le \sum_{j=1}^{m} a_{ij}x_j \quad \forall i\in\{1,\ldots,n\}
$$

$$
x_j,y_i\in\{0,1\}.
$$

Here, $x_j$ indicates whether facility $j$ is selected and $y_i$ indicates whether population centre $i$ is covered. Relaxing both variables to the interval $[0,1]$ produces the LP relaxation. Its optimal objective is an upper bound on the integer optimum.

## Research methodology

```mermaid
flowchart TD
    A[Weighted urban network] --> B[Dijkstra shortest paths]
    B --> C[Coverage matrix and population weights]
    C --> D[Recursive exhaustive search]
    C --> E[Conventional Greedy]
    C --> F[Lazy Greedy]
    C --> G[LP relaxation and ILP]
    F --> H[Local Search]
    D --> I[Comparative evaluation]
    E --> I
    F --> I
    G --> I
    H --> I
    I --> J[Research findings]
```

The diagram describes the final integrated experiment. During development, each research track generates its own inputs and runs independently.

### Hybrid LG-LS

1. Construct an initial facility configuration using Lazy Greedy.
2. Evaluate exchanges between selected and unselected facilities.
3. Accept the best strictly improving exchange.
4. Repeat until no improving exchange exists or the iteration limit is reached.

Because only improving exchanges are accepted, the resulting coverage cannot be worse than the initial solution. Lazy Greedy and Local Search are established techniques; the research contribution is their integration and comparative experimental evaluation, not a claim of unprecedented algorithmic novelty.

## Repository structure

The following is the planned repository layout. Individual study READMEs will document their actual execution commands.

```text
emergency-facility-optimization/
├── study_1_graph_exact/
│   ├── algorithms.py
│   ├── generate_data.py
│   ├── experiments.py
│   ├── tests.py
│   ├── results/
│   └── README.md
├── study_2_greedy_hybrid/
│   ├── algorithms.py
│   ├── generate_data.py
│   ├── experiments.py
│   ├── tests.py
│   ├── results/
│   └── README.md
├── study_3_math_optimization/
│   ├── algorithms.py
│   ├── generate_data.py
│   ├── experiments.py
│   ├── tests.py
│   ├── results/
│   └── README.md
├── comparative_evaluation/
│   ├── instances/
│   ├── benchmark.py
│   └── results/
├── report/
│   ├── member1.md
│   ├── member2.md
│   ├── member3.md
│   └── final_report.docx
├── requirements.txt
└── README.md
```

## Installation

Recommended Python version: 3.11 or 3.12.

From the repository root, create a virtual environment.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Dependencies: NumPy, SciPy, NetworkX, Pandas, Matplotlib, Seaborn and Pytest. No GPU, database or external optimization solver is required.

## Running experiments and tests

Once the planned scripts are implemented, run each study independently from its own directory. For example, from the repository root:

```bash
cd study_3_math_optimization
python experiments.py
python -m pytest tests.py -v
```

Use the corresponding study directory for the other two tracks. Each study README should specify any required parameters, data generation steps and output locations. The final benchmark will be run through `comparative_evaluation/benchmark.py` once integration is complete.

## Data and integration conventions

Each member may use independent internal functions and data structures. Common benchmark instances use the following NumPy representation:

| Field | Format | Description |
| --- | --- | --- |
| `A` | Boolean array, shape `(m, n)` | `A[j, i]` indicates whether facility `j` covers centre `i` |
| `W` | Nonnegative integer array, shape `(n,)` | Population weights |
| `k` | Integer, `0 <= k <= m` | Maximum number of facilities |

Facility indices are zero-based. Export common instances as `.npz` files with keys `A`, `W`, and `k`. Save measurements as CSV, together with random seeds and experimental parameters.

Suggested result columns:

```text
instance_id,seed,m,n,k,algorithm,runtime_ms,objective,status,upper_bound,marginal_evaluations
```

A feasible objective counts each covered population centre only once. LP outputs are fractional solutions and upper bounds, not feasible integer placements. An ILP incumbent obtained at a time limit must not be reported as a proven optimum.

## Evaluation and reproducibility

| Metric | Purpose |
| --- | --- |
| Execution time | Computational efficiency |
| Population coverage | Fraction of the total population served |
| Approximation ratio | Feasible objective relative to a proven optimum |
| Optimality gap | Relative deviation from a proven optimum |
| LP upper bound | Quality certification when an exact optimum is unavailable |
| Marginal-gain evaluations | Efficiency of Lazy Greedy |
| Local search improvement | Additional coverage from facility exchanges |
| Scalability | Performance as input size increases |

Experiments use fixed random seeds, repeated trials, and recorded solver statuses. Preprocessing and optimization runtimes are reported separately. Direct cross-track comparisons must use identical instances and the same machine. Exhaustive search is restricted to small instances, and computational time limits are recorded rather than hidden.

## Research tracks and team contributions

| Member | Research track | Main responsibilities |
| --- | --- | --- |
| Member 1 | Graph modelling and exact algorithms | Dijkstra, recursive exhaustive search, graph generation, coverage construction, NP-hardness and scalability analysis |
| Member 2 | Greedy and hybrid approximation | Greedy, Lazy Greedy, LG-LS, marginal-gain efficiency, local search improvement and correctness |
| Member 3 | Mathematical optimization | LP relaxation, ILP, solver analysis, optimality bounds and comparative benchmarking utilities |

Each member independently implements, tests, benchmarks and documents their assigned algorithms. All members contribute to the final report, integration, interpretation of findings and presentation.

## Research outputs

The planned deliverables are:

- Implementations of the seven algorithmic components and correctness tests.
- Reproducible synthetic datasets, benchmark scripts and raw CSV measurements.
- Publication-quality figures covering network accessibility, exact-search scaling, approximation quality, lazy evaluation, local search convergence and optimization bounds.
- A comparative research report containing mathematical formulation, complexity analysis, methodology, results, limitations and conclusions.

## Project status

Research and implementation in progress. Experimental results and final conclusions will be added after verification. No performance improvements are claimed before benchmarking.

## References

The final report will include verified references covering the Maximum Coverage Problem, facility location, greedy approximation, lazy evaluation and local search.
