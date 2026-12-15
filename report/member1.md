# Member 1: Graph Modelling and Exact Search (Dijkstra, Recursive Exhaustive Search)

*Draft for the final report. Covers the introduction, the road-network model, NP-hardness, Dijkstra's algorithm, coverage-matrix construction and recursive exhaustive search, their correctness and complexity, the Study 1 experiments, and the discussion of RQ1. All numbers come from the CSV files in `study_1_graph_exact/results/`, measured on one Windows 11 laptop (Intel, Python 3.12.10, NumPy 2.5.3, NetworkX 3.6.1). Section 9 (cross-track results) will be completed after the integrated benchmark. References must be checked against the original sources before submission.*

---

## 1. Introduction

Emergency services such as ambulance stations, fire stations and relief centres are only useful to people who can be reached quickly. A city can afford only a limited number of such facilities, so planners must decide where to put them so that as many people as possible live within an acceptable response time.

This is the **maximum coverage problem**: choose at most $k$ sites from $m$ candidates so that the total population within reach of at least one chosen site is as large as possible [1], [2]. It is NP-hard (Section 3), so exact methods become impractical as the number of candidates grows, while fast approximation methods may miss the best answer.

The project studies this trade-off. This track builds the inputs and the ground truth that the other tracks are measured against:

1. **Graph modelling.** Synthetic cities are generated as weighted road networks, and Dijkstra's algorithm turns travel times into a coverage matrix.
2. **Exact search.** A recursive exhaustive search finds the true optimum on small instances. It is the reference for the approximation ratios of Greedy, Lazy Greedy and LG-LS (Member 2) and for checking the ILP (Member 3).
3. **Scalability.** Measuring how the cost of exact search grows answers **RQ1** and shows why approximation is needed.

## 2. Graph Model

### 2.1 Road Network

A city is an undirected weighted graph $G = (V, E)$:

- a **node** $v \in V$ is a location with a population $w_v \ge 0$;
- an **edge** $\{u, v\} \in E$ is a road, with a travel time $t(u, v) > 0$ in minutes;
- a subset $J \subseteq V$ of $m$ nodes are **candidate sites** where a facility may be built.

Every node is also a demand centre, so the set of centres is $I = V$ and $n = |V|$. The travel time $d(j, i)$ from site $j$ to centre $i$ is the length of the shortest path between them, and $d(j, i) = \infty$ if no path exists. Roads are two-way, so $d(j, i) = d(i, j)$.

### 2.2 Coverage Matrix and Response Time

A centre is **covered** by a site if it can be reached within the response time $T$:

$$
a_{ji} = \begin{cases} 1 & d(j, i) \le T \\ 0 & \text{otherwise} \end{cases}
$$

The coverage matrix $A = (a_{ji})$ has shape $(m, n)$, with sites as rows, as in the shared convention (Member 3, Section 1). Unreachable centres have $d = \infty > T$, so they are never covered. Once $A$ is built, the graph is no longer needed: every optimisation method works only with $A$, the populations $W$ and the budget $k$, so all methods solve exactly the same problem.

**Choosing $T$.** A fixed $T$ would make large cities trivial (every site reaches everything) or small cities hopeless (no site reaches anything), which would distort comparisons across sizes. $T$ is therefore set per city to the 15th percentile of all finite site-to-centre travel times, so that each site reaches about 15% of the city at every size. In the experiments this gave $T$ between 16.5 and 32.2 minutes.

### 2.3 Synthetic City Generator

Cities are random geometric graphs [3]: $V$ points are placed uniformly at random in a unit square, and two points are joined by a road if they are within distance $r$ of each other. Unlike a fully random graph, this connects only nearby places, which is closer to a real road network. The radius is chosen so that each node has about $\bar d$ neighbours on average: a circle of radius $r$ contains on average $(V-1)\pi r^2$ other points, so $r = \sqrt{\bar d / (\pi (V - 1))}$. Two densities are used: sparse ($\bar d = 4$) and dense ($\bar d = 8$). Nodes near the border of the square have fewer neighbours, so the realised degrees are a little lower.

- **Travel time** of a road = its length × 60 minutes × a random congestion factor in $[1, 1.5)$.
- **Populations** are random integers in $[100, 5000]$.
- **Candidate sites** are a random 20% of the nodes ($m = V/5$), as in the project plan.
- **Connectivity.** At these densities the raw graph often splits into separate "islands": 5–38 islands for the sparse cities, 1–2 for the dense ones. A real road network is connected, so the generator joins the islands one at a time with the shortest possible extra road (from the island containing node 0 to the nearest node outside it). $c$ islands need exactly $c - 1$ extra roads. The tests also use unconnected cities to check that unreachable centres are handled correctly.
- **Reproducibility.** Every random choice comes from one generator seeded with the city's `seed`, so the same seed always rebuilds the same city.

## 3. NP-Hardness

The decision version of weighted maximum coverage asks: given $A$, $W$, a budget $k$ and a target $P$, is there a set $S$ of at most $k$ sites with $f(S) \ge P$?

**Proposition 1.** Weighted maximum coverage is NP-hard.

*Proof (reduction from Set Cover).* Set Cover asks: given a universe $U$ of $n$ elements, subsets $S_1, \dots, S_m \subseteq U$ and an integer $k$, can at most $k$ of the subsets together contain every element? It is NP-complete [4]. Given such an instance, build a coverage instance with one site per subset and one centre per element, $a_{ji} = 1$ exactly when element $i \in S_j$, every weight $w_i = 1$, the same budget $k$, and target $P = n$. A set of sites covers population $n$ exactly when the corresponding subsets contain every element, so the answers are the same. The construction takes $O(mn)$ time. A polynomial-time algorithm for maximum coverage would therefore solve Set Cover in polynomial time. $\square$

**Remark (the graph version is no easier).** Any coverage matrix can also be produced by a road network. Make one node per site and one per centre, give every site node population 0, add a road of length 1 between site $j$ and centre $i$ whenever $a_{ji} = 1$, and set $T = 1$. A centre directly joined to $j$ is at distance 1. Any other path from $j$ has to pass through another centre and another site before it reaches $i$, so it has length at least 3. The covered centres are therefore exactly the ones in $A$. So restricting the problem to shortest-path coverage on graphs does not make it easier in the worst case.

## 4. Methods

### 4.1 Dijkstra's Algorithm

Dijkstra's algorithm [5] computes the shortest travel time from one source to every node when all road times are positive. The implementation is our own; NetworkX is used only to check it.

```
Dijkstra(adj, s):
    dist[v] ← ∞ for all v ;  dist[s] ← 0
    settled[v] ← false for all v
    heap ← {(0, s)}                                  # binary min-heap
    while heap not empty:
        (d, u) ← pop the smallest entry
        if settled[u]: continue                      # outdated entry, skip
        settled[u] ← true
        for each road (u, v) with time t:
            if d + t < dist[v]:
                dist[v] ← d + t
                push (dist[v], v)
    return dist
```

Instead of a "decrease-key" operation, a node whose distance improves is pushed again, and older, larger entries are skipped when they reach the top ("lazy deletion"). This needs only Python's standard `heapq` module.

**Correctness.** *Invariant:* when a node $u$ is settled with value $d$, $d$ is the true shortest distance from $s$ to $u$. Suppose some path $P$ from $s$ to $u$ were shorter than $d$. $P$ starts inside the settled set and ends outside it, so it has a first node $y$ outside the settled set, reached from a settled node $x$. When $x$ was settled, the road $(x, y)$ was relaxed, so $y$ is on the heap with a value at most the length of $P$ up to $y$. Road times are positive, so that is at most the length of $P$, which is less than $d$. But the heap returned $u$ with value $d$ as its smallest entry, so every entry on the heap is at least $d$: a contradiction. Nodes that are never settled have no path from $s$ and keep $\infty$.

### 4.2 Coverage Preprocessing

Dijkstra is run once from each of the $m$ candidate sites, giving an $m \times V$ matrix of travel times $D$. The threshold $T$ is taken from $D$ (Section 2.2), and $A = (D \le T)$ is a single NumPy comparison.

### 4.3 Recursive Exhaustive Search

The search tries every set of exactly $\min(k, m)$ sites. Sets of exactly that size are enough because coverage is **monotone**: adding a site never uncovers a centre, so some optimal set uses the full budget.

The recursion goes through the sites in order $0, 1, \dots, m-1$ and branches twice at each one: *take* site $j$ or *skip* it.

```
Search(j, chosen):
    if |chosen| = k:                         # a complete set
        score it; keep it if strictly better than the best so far
        return
    if (m − j) < (k − |chosen|): return      # not enough sites left: prune
    Search(j + 1, chosen ∪ {j})              # take j
    Search(j + 1, chosen)                    # skip j
```

A count $c_i$ of chosen sites covering each centre $i$ is kept up to date: taking site $j$ adds row $j$ of $A$ to $c$, and returning from that branch subtracts it again (backtracking). The score of a complete set is $\sum_{i : c_i > 0} w_i$, which counts each covered centre once.

**Correctness.** Each set of $k$ sites corresponds to exactly one sequence of take/skip decisions, so every set is reached exactly once. Pruning removes only branches that cannot be completed to $k$ sites. The search therefore scores every candidate set and returns the best. "Take" is explored before "skip", so sets are visited in lexicographic order, and keeping only strictly better scores returns the lexicographically first optimal set when there are ties.

**Counting.** Let $N(m, k)$ be the number of complete sets reached. Taking the first site leaves $N(m-1, k-1)$ completions, and skipping it leaves $N(m-1, k)$:

$$
N(m, k) = N(m-1, k-1) + N(m-1, k), \qquad N(m, 0) = 1, \quad N(m, k) = 0 \text{ if } m < k .
$$

This is Pascal's rule, so $N(m, k) = \binom{m}{k}$. For example, $\binom{100}{10} \approx 1.73 \times 10^{13}$, the plan's motivating example.

## 5. Complexity

| Step | Time | Extra space |
|---|---|---|
| Dijkstra, one source | $O((V + E)\log V)$ | $O(V + E)$ |
| Coverage preprocessing ($m$ sources + threshold + matrix) | $O(m (V + E)\log V + mV)$ | $O(mV)$ |
| Recursive exhaustive search | $O\big(\binom{m}{k} \, k \, n\big)$ | $O(n + m)$ besides $A$ |

**Dijkstra.** Every node is settled once and every road is relaxed at most twice (once from each end). Each relaxation pushes at most one heap entry, so the heap holds $O(E)$ entries and each push or pop costs $O(\log E) = O(\log V)$.

**Preprocessing.** $m$ runs of Dijkstra. Choosing $T$ takes a percentile of the $mV$ distances, which NumPy finds by partial selection in $O(mV)$ time on average, and building $A$ costs $O(mV)$. With $m = V/5$ and $E = O(V)$ for these road networks, the Dijkstra part is $O(V^2 \log V)$.

**Exhaustive search.** Scoring each of the $\binom{m}{k}$ complete sets costs $O(n)$. Every "take" step costs $O(n)$. Each take step adds a site to a partial set that is the first $t$ sites, for some $t \le k$, of at least one complete set, and each complete set has only $k$ such prefixes, so there are at most $k\binom{m}{k}$ take steps. Skip steps cost $O(1)$. The total is $O(\binom{m}{k} \, k \, n)$. The extra memory is the count array ($O(n)$) and the recursion stack (depth at most $m + 1$).

## 6. Related Work

Covering models for emergency services go back to Toregas et al. [1], who placed the minimum number of facilities so that everyone is within a given response time (the location set covering problem). Church and ReVelle [2] introduced the maximal covering location problem, which fixes the number of facilities and maximises the covered population; this is the problem studied here. Karp [4] proved Set Cover NP-complete, which gives the hardness result in Section 3. Dijkstra [5] introduced the shortest-path algorithm used to build coverage sets, and Cormen et al. [6] give the binary-heap analysis used in Section 5. Random geometric graphs, used here as synthetic road networks, are studied in depth by Penrose [3]. NetworkX [7] is used to generate the graphs and as an independent check of our Dijkstra implementation.

## 7. Experimental Method

**Validation.** A pytest suite (95 tests) checks:

- Dijkstra against NetworkX's `single_source_dijkstra_path_length` from every candidate site on 36 generated cities (three sizes, both densities, three seeds, with and without joining islands), plus a hand-checked graph;
- that unreachable centres are never covered, however large $T$ is;
- exhaustive search against an independent `itertools.combinations` brute force on 61 instances, and the plan's 3 × 6 example (optimum 6);
- that the number of sets scored equals $\binom{m}{k}$;
- the budget, no duplicate sites, no double counting, empty coverage rows and columns, $k = 0$, $k > m$, invalid inputs, inputs left unchanged, the benchmark output format, generator reproducibility and saving/loading instances.

**Experiments.**

| ID | Question | Configuration |
|---|---|---|
| E1 | How does preprocessing scale with graph size and density? | $V \in \{50, 100, 200, 400\}$, sparse and dense, 3 seeds, $m = V/5$ |
| E2 | How does the cost of exact search grow with the number of candidates? (RQ1) | $m \in \{10, 15, 20, 25\}$ ($V = 5m$), $k \in \{3, 4\}$, sparse, 5 seeds |

The plan suggested $m$ from 10 to 20; $m = 25$ was added because it still runs in under 0.1 s and makes the growth easier to see.

**Timing.** Each call is timed with `time.perf_counter`. Calls under 100 ms are repeated up to 5 times and the median is kept, since the methods are deterministic and only the runtime varies. Nothing is printed inside a timed region, and graph generation is not timed. E1 times Dijkstra from every candidate plus building $A$; E2 times the exhaustive search alone. Results are reported as the median and range over seeds.

## 8. Results

### 8.1 Validation

All 95 tests pass. Our Dijkstra matches NetworkX on every node of every test graph, including the unreachable ones, and exhaustive search matches the brute force in every case.

### 8.2 Preprocessing (E1, Figure 3)

| $V$ | $m$ | Sparse: roads | Sparse: time (ms) | Dense: roads | Dense: time (ms) |
|---|---|---|---|---|---|
| 50 | 10 | 98 | 0.55 | 161 | 0.79 |
| 100 | 20 | 191 | 2.16 | 344 | 2.99 |
| 200 | 40 | 373 | 7.66 | 731 | 13.54 |
| 400 | 80 | 783 | 37.82 | 1535 | 55.06 |

*Median over 3 seeds; per-seed values are in `E1_preprocessing.csv`.*

- On a log–log scale, time grows with a slope of 2.01 (sparse) and 2.05 (dense), so roughly as $V^2$. This matches the analysis: the number of Dijkstra runs $m = V/5$ grows with $V$, and each run is $O((V+E)\log V)$ with $E \approx 2V$–$4V$.
- Dense graphs have 1.6–2.0× as many roads and take 1.4–1.8× as long.
- Even the largest city takes under 60 ms. Preprocessing is a negligible one-time cost compared with exact search.

### 8.3 Exhaustive Search (E2, Figure 2): RQ1

| $m$ | $k$ | $\binom{m}{k}$ | Runtime, median (range) ms | µs per set | Optimal coverage, median (range) |
|---|---|---|---|---|---|
| 10 | 3 | 120 | 0.72 (0.63–0.93) | 6.0 | 58.2% (51.1–60.2%) |
| 10 | 4 | 210 | 1.24 (1.20–1.27) | 5.9 | 67.0% (56.6–71.8%) |
| 15 | 3 | 455 | 2.54 (2.36–2.68) | 5.6 | 56.0% (50.5–64.3%) |
| 15 | 4 | 1,365 | 8.17 (7.58–10.41) | 6.0 | 66.4% (58.2–73.9%) |
| 20 | 3 | 1,140 | 6.92 (5.80–7.42) | 6.1 | 62.3% (58.9–65.7%) |
| 20 | 4 | 4,845 | 27.68 (26.33–30.33) | 5.7 | 73.6% (71.6–76.9%) |
| 25 | 3 | 2,300 | 15.41 (14.38–17.34) | 6.7 | 61.5% (54.7–67.2%) |
| 25 | 4 | 12,650 | 79.94 (71.73–88.81) | 6.3 | 71.9% (63.2–76.4%) |

- **The number of sets scored equals $\binom{m}{k}$ exactly** in all 40 runs, confirming the recurrence in Section 4.3.
- **Time per set is almost constant**: 5.1–7.8 µs across all runs (median 6.0 µs). Runtime is therefore proportional to $\binom{m}{k}$, as the $O(\binom{m}{k} k n)$ bound predicts; with $n = 5m$ growing only from 50 to 125, the extra $n$ factor is small at these sizes.
- **The budget matters as much as the number of sites.** Raising $k$ from 3 to 4 multiplies the runtime by 1.7, 3.2, 4.0 and 5.2 for $m = 10, 15, 20, 25$. The ratio $\binom{m}{4} / \binom{m}{3} = (m-3)/4$ predicts 1.75, 3.0, 4.25 and 5.5.
- **The recursion overhead is small.** The total number of recursive calls is only 2.3–3.1 times the number of complete sets, because pruning cuts off branches that cannot reach $k$ sites.

**Extrapolation.** At the measured median of 6.0 µs per set on this laptop:

| $m$ | $k$ | $\binom{m}{k}$ | Estimated time |
|---|---|---|---|
| 40 | 5 | 658,008 | about 4 s |
| 60 | 5 | 5,461,512 | about 33 s |
| 80 | 10 | $1.6 \times 10^{12}$ | about **114 days** |
| 100 | 10 | $1.7 \times 10^{13}$ | about **3.3 years** |

These are estimates, not measurements. They assume the per-set cost stays constant, while it actually grows slowly with $n$, so they are, if anything, optimistic.

### 8.4 The Network View (Figure 1)

Figure 1 shows one sparse city ($V = 100$, 191 roads, $m = 20$, seed 0) with the optimal placement for $k = 4$ found by exhaustive search ($\binom{20}{4} = 4{,}845$ sets). With $T = 23.4$ minutes, the four sites cover 182,332 of 254,482 people (71.6%). The chosen sites are spread across the city rather than clustered in its densest part. Covering a dense area twice adds nothing, so the optimum spreads out. The uncovered people sit on long, thinly connected branches at the edges, where reaching them would take a whole facility for a small population.

### 8.5 Common Instances for the Integrated Benchmark

Six graph-derived instances were exported to `comparative_evaluation/instances/` in the shared `.npz` format, each with a `.json` file recording the seed, the graph parameters, $T$ and the candidate nodes.

| Instance | $m$ | $n$ | $k$ | $\binom{m}{k}$ | Exhaustive optimum |
|---|---|---|---|---|---|
| `graph_V50_sparse_m10_k3_s100` | 10 | 50 | 3 | 120 | 66,864 (47.0%) |
| `graph_V75_sparse_m15_k3_s101` | 15 | 75 | 3 | 455 | 109,581 (58.4%) |
| `graph_V100_sparse_m20_k4_s102` | 20 | 100 | 4 | 4,845 | 194,871 (75.0%) |
| `graph_V100_dense_m20_k4_s103` | 20 | 100 | 4 | 4,845 | 166,993 (69.5%) |
| `graph_V300_sparse_m60_k5_s104` | 60 | 300 | 5 | 5,461,512 | not run (above benchmark cap) |
| `graph_V400_dense_m80_k10_s105` | 80 | 400 | 10 | $1.6 \times 10^{12}$ | not run (about 114 days) |

The first four have certified optima from exhaustive search, so the other methods can be given exact approximation ratios on them. The last two exceed the benchmark's default exhaustive limit of 2,000,000 sets, so they will be compared against the ILP or the LP bound.

## 9. Cross-Track Results

*Pending the integrated benchmark run (`comparative_evaluation/benchmark.py`) on the six common instances on one machine. This section will report (a) whether exhaustive search and the ILP agree on the four small instances, which is one of the plan's mandatory checks, and (b) the runtime of exhaustive search next to the ILP and the approximation methods on identical inputs.*

## 10. Discussion

**RQ1: How does the cost of exact algorithms increase with problem size?** As fast as the number of possible placements, $\binom{m}{k}$. The measurements show this directly: every run scored exactly $\binom{m}{k}$ sets at an almost constant cost of about 6 µs each. Exhaustive search is instant at the sizes used for validation (under 0.1 s up to $m = 25$, $k = 4$), but $\binom{m}{k}$ grows so quickly that a modest city with 80 candidate sites and 10 facilities would take months. Increasing the budget hurts as much as adding candidates: each extra facility multiplies the work by about $(m - k)/(k + 1)$. This is the practical meaning of NP-hardness for this problem. Exact enumeration serves well as a reference on small instances, but it cannot be the planning tool for realistic sizes, which motivates the approximation methods of Member 2 and the solver-based approach of Member 3.

By contrast, building the instance is cheap. Turning a 400-node road network into a coverage matrix took under 60 ms, growing about as $V^2$. Almost all of the difficulty lies in choosing the sites, not in computing who can reach whom.

## 11. Limitations

- **Synthetic cities.** Random geometric graphs with random populations are a simple stand-in for real road networks. They capture locality (roads join nearby places) but not hierarchies such as highways, one-way streets or the clustering of real populations.
- **Relative response time.** $T$ is set per city as a percentile of travel times, so each site always reaches about 15% of its city. This keeps the problem comparably hard across sizes but differs from practice, where $T$ is a fixed service standard.
- **Joining islands.** The extra roads that connect islands are a modelling choice; they make every city connected but are not derived from any real network.
- **Small exact sizes.** Exhaustive search was measured only up to $m = 25$, $k = 4$. Larger cases are extrapolated (Section 8.3), not measured.
- **Python timings.** All timings come from pure Python with NumPy on one laptop. They show how cost grows, which is the question here, but absolute values would differ in a compiled language or on other hardware. Results from different machines must not be compared directly; cross-track speed comparisons come only from the integrated benchmark.

## References

*Check each reference against the original source before submission.*

[1] C. Toregas, R. Swain, C. ReVelle, and L. Bergman, "The location of emergency service facilities," *Operations Research*, vol. 19, no. 6, pp. 1363–1373, 1971.

[2] R. Church and C. ReVelle, "The maximal covering location problem," *Papers of the Regional Science Association*, vol. 32, no. 1, pp. 101–118, 1974.

[3] M. Penrose, *Random Geometric Graphs*. Oxford, U.K.: Oxford University Press, 2003.

[4] R. M. Karp, "Reducibility among combinatorial problems," in *Complexity of Computer Computations*, R. E. Miller and J. W. Thatcher, Eds. New York, NY, USA: Plenum Press, 1972, pp. 85–103.

[5] E. W. Dijkstra, "A note on two problems in connexion with graphs," *Numerische Mathematik*, vol. 1, pp. 269–271, 1959.

[6] T. H. Cormen, C. E. Leiserson, R. L. Rivest, and C. Stein, *Introduction to Algorithms*, 3rd ed. Cambridge, MA, USA: MIT Press, 2009.

[7] A. A. Hagberg, D. A. Schult, and P. J. Swart, "Exploring network structure, dynamics, and function using NetworkX," in *Proc. 7th Python in Science Conf. (SciPy 2008)*, 2008, pp. 11–15.
