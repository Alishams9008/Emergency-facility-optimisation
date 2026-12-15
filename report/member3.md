# Member 3: Mathematical Optimization (LP Relaxation and ILP)

*Draft for the final report. Covers the problem formulation (shared section, to be reviewed by Members 1 and 2), the LP and ILP methods, their complexity, the Study 3 experiments, and the method for the integrated comparison. All numbers come from the CSV files in `study_3_math_optimization/results/`. References must be checked against the original sources before submission.*

---

## 1. Problem Formulation

### 1.1 Notation

Every method in the project solves the same instance: a coverage matrix, a population vector and a budget. Member 1 derives the coverage matrix from shortest-path travel times. The optimization methods do not see the graph.

| Symbol | Meaning |
|---|---|
| $I$, $n=\lvert I\rvert$ | Population centres |
| $J$, $m=\lvert J\rvert$ | Candidate facility sites |
| $k$ | Maximum number of facilities, $0 \le k \le m$ |
| $w_i \ge 0$ | Population of centre $i$ (an integer) |
| $a_{ij} \in \{0,1\}$ | 1 if site $j$ reaches centre $i$ within the response time $T$ |
| $x_j$ | 1 if site $j$ is opened |
| $y_i$ | 1 if centre $i$ is covered |

In code the matrix is stored facility-first: `A[j, i]` $= a_{ij}$, with shape $(m, n)$.

### 1.2 Integer Linear Program

$$
\begin{aligned}
\max\quad & Z = \sum_{i\in I} w_i\, y_i \\
\text{s.t.}\quad & \sum_{j\in J} x_j \le k && \text{(budget)}\\
& y_i \le \sum_{j\in J} a_{ij}\, x_j && \forall i \in I \quad \text{(coverage)}\\
& x_j \in \{0,1\},\; y_i \in \{0,1\}
\end{aligned}
$$

A centre can count as covered only if at least one open site reaches it, and its population is counted once however many sites reach it. This matches the shared evaluator used by all three tracks. The model has $m+n$ variables and $n+1$ constraints. The constraint matrix has $m + \mathrm{nnz}(A) + n$ nonzero entries.

The **LP relaxation** replaces the integrality conditions with $0 \le x_j \le 1$ and $0 \le y_i \le 1$. Write $\mathrm{OPT}$ for the ILP optimum and $\mathrm{LP}$ for the relaxation's optimum.

### 1.3 Properties Used in This Study

**Proposition 1 (the LP is an upper bound).** $\mathrm{LP} \ge \mathrm{OPT}$.

*Proof.* Every integer-feasible $(x, y)$ satisfies the relaxed constraints, so the LP maximises the same objective over a superset of the ILP's feasible set. $\square$

The bound need not be tight. Take the Fano plane: 7 centres with unit population and 7 sites, each covering 3 centres, where every two sites share exactly one centre. With $k=2$, any pair of sites covers $3+3-1=5$ centres, so $\mathrm{OPT}=5$. Setting every $x_j = 2/7$ uses the budget exactly. Each centre lies on 3 sites, so $\sum_j a_{ij}x_j = 6/7$ and $y_i = 6/7$, giving an LP value of $6$. This value is also the largest possible: the objective is at most $\sum_i \sum_j a_{ij}x_j = 3\sum_j x_j \le 6$. The LP therefore overestimates the optimum by 20% on this instance. For maximum coverage in general, the gap is bounded: pipage rounding [5] shows $\mathrm{OPT} \ge (1-1/e)\,\mathrm{LP}$, so the LP bound is never more than about 58% above the optimum.

**Proposition 2 (only $x$ needs to be integer).** Relaxing $y_i \in \{0,1\}$ to $0 \le y_i \le 1$ while keeping $x$ binary does not change the optimum.

*Proof.* Fix any binary $x$. Each $y_i$ appears in exactly one constraint, and it has a nonnegative objective coefficient, so an optimal choice is $y_i = \min\!\left(1, \sum_j a_{ij}x_j\right)$. With $x$ binary the sum is a nonnegative integer, so this $y_i$ is 0 or 1. $\square$

The implementation uses this mixed formulation by default because the solver then branches only on the $m$ site variables. Experiment E5 compares it with the formulation in which $y$ is binary as well.

**Proposition 3 (certifying optimality).** Suppose all populations are integers, $S$ is a feasible placement with value $f(S)$, and $U$ is a valid upper bound with $U - f(S) < 1$. Then $S$ is optimal.

*Proof.* Every feasible value is an integer in $[f(S), U]$, and this interval contains no integer greater than $f(S)$. $\square$

When the solver reaches its time limit, it returns a feasible incumbent with value $f$ and a dual bound $U_{\text{ILP}}$. The study then reports $U = \min(\mathrm{LP}, U_{\text{ILP}})$, the tightest bound available. The ratio $f/U$ is a certified lower bound on $f/\mathrm{OPT}$. It is not the exact approximation ratio.

## 2. Methods

### 2.1 Implementation

Both models are built once as a sparse matrix (`scipy.sparse`, CSR format). The objective is negated, because SciPy minimises. Both solvers call HiGHS [3] through SciPy [4]:

- **LP:** `scipy.optimize.linprog(method="highs")`. It returns the bound and the fractional $x$. It never returns facility sites: a fractional solution is not a placement.
- **ILP:** `scipy.optimize.milp` with integrality on $x$ only (Proposition 2) and a time limit, 10 s unless stated otherwise.

### 2.2 Choices That Affect Correctness

1. **Optimality tolerance.** By default HiGHS stops as soon as the gap between its incumbent and its dual bound is below 0.01%, and it then reports "optimal". Such an answer can be slightly below the true optimum without any proof. The implementation sets the relative gap tolerance to zero and keeps the solver's own bound. A result is labelled `optimal` only when Proposition 3 holds; otherwise it is labelled `gap_tolerance` or `time_limit`.
2. **Re-scoring.** The selected sites are read from $x_j > 0.5$ and scored again with the shared evaluator. The solver's floating-point $y$ values are not used. A selection larger than $k$ raises an error.
3. **Status reporting.** Solver statuses are stored as given. A time-limited incumbent is never reported as an optimum, and an LP solution is never counted as a feasible placement.
4. **Degenerate inputs.** $k = 0$, $k \ge m$, sites that cover nothing, centres that no site covers, zero populations, and instances with $m = 0$ or $n = 0$ are all handled. Each has a test with a known answer.

### 2.3 Complexity

| Step | Time | Space |
|---|---|---|
| Build the model | $O(m + n + \mathrm{nnz}(A))$ | $O(m + n + \mathrm{nnz}(A))$ |
| LP relaxation | Polynomial in the input size with interior-point methods [6]. The solver used here runs dual simplex, which is exponential in the worst case but fast in practice. | Solver-dependent |
| ILP | NP-hard in general (Member 1's section). Branch and bound over $m$ binary variables can explore up to $2^{m+1}-1$ nodes, each requiring an LP solve. | Solver-dependent |
| Re-scoring a placement | $O(kn)$ | $O(n)$ |

No tighter bound is claimed for HiGHS: its presolve, cutting planes and heuristics have no clean worst-case analysis. Measured runtimes are reported instead.

## 3. Related Work

Church and ReVelle [1] introduced the maximal covering location problem, which maximises the population covered by a fixed number of facilities. It is the model used here. It followed the location set covering model of Toregas et al. [2], which minimises the number of facilities needed to cover every demand point, and was motivated by emergency services. Nemhauser, Wolsey and Fisher [7] proved the $(1-1/e)$ guarantee for greedy selection that Member 2's methods rely on. Ageev and Sviridenko [5] showed that the LP relaxation of maximum coverage can be rounded to an integer solution worth at least $1-1/e$ of the LP value, which bounds how loose the LP bound in this study can be. HiGHS [3] is the open-source LP and MIP solver used through SciPy [4].

## 4. Experimental Method

**Instances.** The study uses its own generator, separate from the other tracks. Population weights are drawn from a lognormal distribution, rounded and clipped to the integers 1–1000. There are three families:

- **Random sparse:** each site covers each centre independently with probability 0.05.
- **Random dense:** the same, with probability 0.15.
- **Overlapping hotspots:** 15% of centres form five high-population clusters (population ×5). Every site is attached to one or two clusters, so many sites compete for the same valuable centres.

Two hand-built instances with known answers (the plan's 3×6 example and the Fano plane) and eight degenerate cases complete the set. Every instance is generated again from its seed and parameters, and seeds are recorded in every CSV row.

**Experiments.**

| ID | Question | Configuration |
|---|---|---|
| E1 | Do LP and ILP agree with exhaustive enumeration? | 100 instances: hand-built and degenerate cases, plus $m \in \{10, 12, 15\}$, $k \in \{2,3,4\}$, both random families, 5 seeds |
| E2 | How tight is the LP bound, and how often is the ILP proven optimal? | $(m,n) \in \{(20,100),(50,300),(100,500)\}$, $k \in \{3,5,10\}$, three families, 5 seeds: 135 instances, 10 s limit |
| E3 | How do LP and ILP runtimes grow? | Overlapping, $m \in \{50,100,200,400\}$, $n = 5m$, $k=10$, 3 seeds |
| E4 | What does a time-limited ILP return? | Overlapping, $m \in \{200, 400\}$, $n=5m$, $k \in \{10, 20\}$, 3 seeds, limits 1 s and 5 s, each run 3 times |
| E5 | Does the formulation matter? | Dense random $m \in \{50,100\}$, $k\in\{3,5,10\}$, plus overlapping $m \in \{100,200\}$, $k=10$; 3 seeds; both formulations on identical instances |

**Measurement.** Runtime is solver time only, measured with `time.perf_counter()`; building the model is recorded separately. Solves under 100 ms are repeated five times and the median is reported. Nothing is printed or plotted during a timed call. All runs used one machine: Linux x86-64, 4 CPUs, Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, recorded in `results/environment.json`.

**Metrics.** Coverage is the objective divided by total population. The LP gap is $(\mathrm{LP} - \mathrm{OPT})/\mathrm{OPT}$, computed only for proven optima. For time-limited runs the reported quantity is the certified ratio $f/U$ from Section 1.3. Relative metrics with a zero denominator are reported as N/A.

## 5. Results

### 5.1 Validation (E1)

On all 100 instances the ILP returned status `optimal`, and its value matched exhaustive enumeration exactly. The LP bound was never below the optimum. It was strictly above the optimum on 8 instances, the largest gap being the Fano plane's 20%, as predicted in Section 1.3. The 201 unit tests in `tests.py` repeat these checks. They also check the budget, duplicate sites, double counting, the status labels and the shared file format.

### 5.2 Bound Quality and Solver Status (E2, Figure 1)

![Figure 1](../study_3_math_optimization/results/figures/fig1_lp_gap_status.png)

*Figure 1. LP bound above the ILP solution for 135 instances. Filled points are proven optima, so the value is the exact integrality gap. Hollow points reached the 10 s limit, so the value only bounds the gap from above.*

| Family | Proven optimal | Median LP gap (proven optima) |
|---|---|---|
| Random, sparse (0.05) | 44 / 45 | 0.00% |
| Random, dense (0.15) | 31 / 45 | 4.25% |
| Overlapping hotspots | 45 / 45 | 0.81% |
| All | 120 / 135 | 0.84% (max 10.92%) |

- **Exact LP solutions.** On 39 of the 135 instances the LP returned an integral $x$. On exactly those instances the LP value equalled the optimum, so the LP alone solved them.
- **Runtimes.** The LP took a median of 8.0 ms (at most 108 ms). The ILP took a median of 58 ms on the instances it solved, but up to 9.8 s.
- **What makes an instance hard.** Coverage density predicts difficulty better than size. Every overlapping instance up to $m=100$ was solved. Among dense random instances, none with $m=100$ and $k \in \{5, 10\}$ was solved within 10 s.
- **Timed-out instances.** On the 15 instances that hit the time limit, the incumbent is certified to be at least 86.9% of the optimum (median 91.3%). On 12 of these 15, the ILP's own bound after 10 s was tighter than the LP bound, so taking the smaller of the two bounds matters.

### 5.3 Scaling (E3, Figure 2)

![Figure 2](../study_3_math_optimization/results/figures/fig2_solver_scaling.png)

*Figure 2. Solve time against instance size for overlapping instances with $k=10$.*

| $m$ | LP median | ILP median | ILP status |
|---|---|---|---|
| 50 | 3.8 ms | 6.6 ms | optimal (3/3) |
| 100 | 22 ms | 2.6 s | optimal (3/3) |
| 200 | 226 ms | 10.0 s | time limit (3/3) |
| 400 | 2.1 s | 10.0 s | time limit (3/3) |

The LP time rises by a factor of about 6–10 for each doubling of $m$ (with $n = 5m$), but it stays within a few seconds. The ILP time rises by a factor of about 400 between $m = 50$ and $m = 100$, and the ILP cannot finish at $m \ge 200$ within the limit.

### 5.4 Time-Limited ILP Runs (E4, Figure 3)

![Figure 3](../study_3_math_optimization/results/figures/fig3_time_limit.png)

*Figure 3. Best ILP solution at 1 s and 5 s limits, as a percentage of the tightest certified bound for each instance.*

- **$m = 200$: more time helped on every instance.** The incumbent rose from 73–87% of the bound at 1 s to 95–98% at 5 s.
- **$m = 400$: more time made 5 of 6 instances worse.** On one instance the incumbent fell from 83% to 57.5%. A possible cause, not tested here, is that the solver's early heuristics behave differently depending on how much time remains. In any case, a longer limit can end with a worse incumbent.
- **Repeat runs.** Three repeats of every run gave identical values, so on this machine the effect is reproducible rather than random variation.
- **Practical consequence.** A time-limited ILP is not a dependable way to obtain a good solution on large instances. Its bound, however, remains valid.

### 5.5 Formulation (E5, Figure 4)

![Figure 4](../study_3_math_optimization/results/figures/fig4_formulation.png)

*Figure 4. Integrality on $x$ only (default) against integrality on $x$ and $y$, on 24 identical instances.*

- **Where both formulations proved optimality (12 instances):** they reached the same optimum, as Proposition 2 requires. The $x,y$-binary model was a median 1.38 times slower.
- **Where at least one reached the 10 s limit (12 instances):** the $x$-only model found a better incumbent on 9 and an equal one on 3, never a worse one. The largest difference was 90.0% against 59.6% of the bound on the same instance.

## 6. Limitations

- Instances are synthetic. The coverage matrices in this track are drawn directly rather than derived from road networks; the integrated benchmark uses Member 1's graph-derived instances.
- Runtimes come from one machine and one solver (HiGHS through SciPy) with default settings apart from the gap tolerance. Commercial solvers or tuned parameters would change the absolute times and possibly where timeouts begin.
- The time-limit effect in E4 was measured at two limits and six instances per size. It shows that incumbents need not improve with time; it does not measure how often this happens in general.
- The study does not round the LP solution into a placement. The LP serves only as a bound.

## 7. Integrated Comparison Method

The cross-track benchmark (`comparative_evaluation/benchmark.py`) runs Exhaustive search, Greedy, Lazy Greedy, LG-LS, ILP and LP on the same graph-derived instances on one machine. Its rules:

1. **Timing.** The benchmark times every method itself, so self-reported runtimes are not used. Calls under 100 ms are repeated and the median is reported.
2. **Validation.** Every placement is re-scored with one evaluator and checked for budget, duplicate sites and valid indices. A disagreement with a method's self-reported objective is flagged.
3. **Reference value.** The reference is the proven optimum (Exhaustive, or ILP with status `optimal`) when one exists. Exhaustive and ILP must agree, and any result above the reference is flagged as a defect. Otherwise the reference is $\min(\mathrm{LP}, U_{\text{ILP}})$ and the ratio is reported as a lower bound.
4. **Isolation.** Each method receives its own copy of the instance, and a failure in one method is recorded without stopping the run.

Results and the runtime-versus-quality figure will be added once Members 1 and 2 have connected their methods.

## References

*Check each reference against the original source before submission.*

[1] R. Church and C. ReVelle, "The maximal covering location problem," *Papers of the Regional Science Association*, vol. 32, no. 1, pp. 101–118, 1974.

[2] C. Toregas, R. Swain, C. ReVelle, and L. Bergman, "The location of emergency service facilities," *Operations Research*, vol. 19, no. 6, pp. 1363–1373, 1971.

[3] Q. Huangfu and J. A. J. Hall, "Parallelizing the dual revised simplex method," *Mathematical Programming Computation*, vol. 10, no. 1, pp. 119–142, 2018.

[4] P. Virtanen et al., "SciPy 1.0: Fundamental algorithms for scientific computing in Python," *Nature Methods*, vol. 17, pp. 261–272, 2020.

[5] A. A. Ageev and M. I. Sviridenko, "Pipage rounding: A new method of constructing algorithms with proven performance guarantee," *Journal of Combinatorial Optimization*, vol. 8, no. 3, pp. 307–328, 2004.

[6] N. Karmarkar, "A new polynomial-time algorithm for linear programming," *Combinatorica*, vol. 4, no. 4, pp. 373–395, 1984.

[7] G. L. Nemhauser, L. A. Wolsey, and M. L. Fisher, "An analysis of approximations for maximizing submodular set functions—I," *Mathematical Programming*, vol. 14, pp. 265–294, 1978.
