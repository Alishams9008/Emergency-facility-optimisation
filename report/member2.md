# Member 2: Greedy and Hybrid Approximation (Greedy, Lazy Greedy, LG-LS)

*Draft for the final report. Covers Conventional Greedy, Lazy Greedy and the hybrid Lazy Greedy + Local Search (LG-LS), their correctness and complexity, the Study 2 experiments, and the discussion of RQ2–RQ5. All numbers come from the CSV files in `study_2_greedy_hybrid/results/`. Section 8 reports the cross-track benchmark on Member 1's graph-derived instances (`comparative_evaluation/results/benchmark.csv`). References must be checked against the original sources before submission.*

---

## 1. Problem and Notation

This track uses the shared formulation (Member 3, Section 1): a coverage matrix `A` of shape $(m, n)$ with `A[j, i]` $= a_{ij}$, integer populations $w_i \ge 0$, and a budget $k$. For a set $S$ of selected sites, the objective is

$$
f(S) = \sum_{i \in I} w_i \cdot [\,\exists j \in S : a_{ij} = 1\,],
$$

the population of the centres reached by at least one selected site, each centre counted once. The **marginal gain** of a site $j$ with respect to $S$ is

$$
\Delta(j \mid S) = f(S \cup \{j\}) - f(S) = \sum_{i \,:\, a_{ij}=1,\ i \text{ not covered by } S} w_i ,
$$

the population that $j$ would newly cover.

All three methods in this track return a feasible placement of at most $k$ distinct sites, scored by one shared evaluator.

## 2. Methods

### 2.1 Conventional Greedy

Greedy builds the solution one site at a time. Each round computes the marginal gain of every unselected site and adds the site with the largest gain.

```
Greedy(A, W, k):
    S ← ∅ ; covered ← all false
    repeat min(k, m) times:
        for each site j not in S:          # one marginal-gain evaluation each
            g[j] ← Δ(j | S)
        j* ← the site with the largest g[j]; ties → lowest index
        if g[j*] = 0: stop
        S ← S ∪ {j*} ; mark the centres of j* as covered
    return S
```

**Stopping rule.** If the best gain is 0, every uncovered centre with positive population is out of reach of every site. Adding more sites cannot change $f$, and $f(S)$ already equals the population of all reachable centres, which is the largest value any placement can achieve. The method therefore stops with fewer than $k$ sites, which the budget allows ("at most $k$").

### 2.2 Lazy Greedy

Lazy Greedy (accelerated greedy, Minoux [2]) makes the same choices with fewer gain computations. It relies on one simple property.

**Proposition 1 (gains never increase).** If $S \subseteq S'$, then $\Delta(j \mid S') \le \Delta(j \mid S)$ for every site $j$.

*Proof.* Every centre covered by $S$ is also covered by $S'$, so the centres that $j$ would newly cover with respect to $S'$ are a subset of those with respect to $S$. Populations are nonnegative, so the sum over the subset is not larger. $\square$

A gain computed in an earlier round is therefore an **upper bound** on the site's current gain. Lazy Greedy keeps these bounds in a max-priority queue (a binary heap) and recomputes a site only when it reaches the top.

```
LazyGreedy(A, W, k):
    compute Δ(j | ∅) for every site j
    heap ← {(-Δ(j | ∅), j)} ; fresh[j] ← round 0
    for round r = 0, 1, …, min(k, m) − 1:
        while the top entry j has fresh[j] ≠ r:     # stale bound
            pop j ; recompute Δ(j | S) ; fresh[j] ← r ; push it back
        (−g, j) ← top
        if g = 0: stop
        pop j ; S ← S ∪ {j} ; mark its centres as covered
    return S
```

**Proposition 2 (same selections as Greedy).** With ties broken towards the lowest index, Lazy Greedy selects exactly the same sites as Conventional Greedy, in the same order.

*Proof.* Heap entries are ordered by the key $(-\text{gain}, j)$. When a fresh entry $(-g, j)$ is at the top, every other site $j'$ has a stored bound $b' \ge \Delta(j' \mid S)$ by Proposition 1, and $(-g, j) \le (-b', j')$. If $g > b'$, then $j$'s gain is strictly larger than $j'$'s. If $g = b'$, then $j < j'$, and $j'$'s current gain is at most $g$. So $j$ has the largest current gain and, among sites with that gain, the lowest index: Greedy's choice. If $g = 0$, every current gain is 0 and both methods stop. $\square$

Both methods share one gain function, and each call counts as one marginal-gain evaluation. Both counts include the $m$ computations of the first round, so they are directly comparable (RQ3).

### 2.3 Hybrid Lazy Greedy + Local Search (LG-LS)

LG-LS starts from the Lazy Greedy solution and tries to improve it by **single swaps**: remove one selected site $p$ and add one unselected site $q$.

```
LG-LS(A, W, k, L = 10):
    S ← LazyGreedy(A, W, k)
    repeat at most L times:
        (best, p*, q*) ← (0, none, none)
        for each p in S (ascending):
            for each q not in S (ascending):
                δ ← f(S − {p} + {q}) − f(S)        # computed in O(n), see below
                if δ > best: (best, p*, q*) ← (δ, p, q)
        if best = 0: stop                           # S is a local optimum
        S ← S − {p*} + {q*}
    return S
```

The method takes the best swap in each iteration, accepts only **strict** improvements, and breaks ties towards the lowest $p$, then the lowest $q$.

**Evaluating a swap in O(n).** The method keeps, for every centre $i$, the count $c_i$ of selected sites that cover it. For a swap $p \to q$:

- removing $p$ loses the centres covered **only** by $p$: $\text{loss} = \sum_i w_i\,[a_{ip}=1 \wedge c_i = 1]$;
- adding $q$ then gains the centres that $q$ covers and that would be uncovered: $\text{gain} = \sum_i w_i\,[a_{iq}=1 \wedge (c_i = 0 \vee (c_i = 1 \wedge a_{ip}=1))]$;
- $\delta = \text{gain} - \text{loss}$.

After an accepted swap the counts are updated in $O(n)$. For a fixed $p$, the gains of all candidates $q$ are computed together as one matrix–vector product, but each $(p, q)$ pair still costs $O(n)$. A test checks this formula against a full recomputation of $f$ for every possible swap on 60 instances.

**Proposition 3 (the hybrid never loses coverage).** $f(S_{\text{LG-LS}}) \ge f(S_{\text{lazy}})$, and the local search stops after finitely many swaps.

*Proof.* Every accepted swap has $\delta > 0$, so $f$ strictly increases with each swap and is never lower than its starting value $f(S_{\text{lazy}})$. With integer populations each swap adds at least 1, and $f$ is bounded by the total population, so the number of swaps is finite even without the cap $L$. $\square$

## 3. Approximation Guarantee

For weighted maximum coverage with nonnegative populations, greedy selection satisfies

$$
f(S_{\text{greedy}}) \ \ge\ \left(1 - \tfrac{1}{e}\right) f(S^*) \ \approx\ 0.632\, f(S^*),
$$

where $S^*$ is an optimal placement. This is the classical result of Nemhauser, Wolsey and Fisher [1]. It is cited here rather than proved; it rests on Proposition 1 (diminishing gains) and on $f$ never decreasing as sites are added. Feige [4] showed that no polynomial-time algorithm can guarantee a better constant for maximum coverage unless P = NP, so the bound cannot be improved in general.

Combining Proposition 2, Proposition 3 and this bound:

$$
f(S_{\text{LG-LS}}) \ \ge\ f(S_{\text{lazy}}) \ =\ f(S_{\text{greedy}}) \ \ge\ \left(1 - \tfrac{1}{e}\right) f(S^*).
$$

LG-LS therefore keeps the greedy guarantee. The guarantee is a worst case; Section 7 shows how far above it the methods are in practice. Local search does **not** make the method exact: it stops at a *1-swap local optimum*, a solution that no single swap improves, and that solution can still be below the optimum (Section 7.1).

## 4. Complexity

$m$ sites, $n$ centres, budget $k$, at most $L$ accepted swaps.

| Method | Time | Extra space |
|---|---|---|
| Conventional Greedy | $O(kmn)$: at most $k$ rounds, up to $m$ gains of $O(n)$ each | $O(mn)$ weighted copy of `A`, $O(n)$ covered flags |
| Lazy Greedy | $O(km(n + \log m))$ worst case; $O(mn + m\log m)$ for the first round plus $O(n + \log m)$ per recomputation | as Greedy, plus an $O(m)$ heap |
| Local search, one iteration | $O(k(m-k)n)$: $k(m-k)$ swaps of $O(n)$ each | $O((m-k)n)$ for the unselected rows, $O(n)$ counts |
| LG-LS | $O(km(n+\log m) + L\,k(m-k)\,n)$ | as above |

Lazy Greedy's worst case is no better than Greedy's: an adversarial instance can force every bound to be recomputed in every round. Its advantage is empirical. In E2 (Section 7.2) it needed only about 14 recomputations per round after the first (median), at $m = 100$, $k = 10$, against Greedy's 91–99.

Computing the swap delta from counts is what keeps local search practical: recomputing $f$ for each swap from scratch would cost $O(kn)$ per swap instead of $O(n)$.

## 5. Related Work

Church and ReVelle [3] introduced the maximal covering location problem, which maximises the population covered by $k$ facilities; it is the model studied here. Nemhauser, Wolsey and Fisher [1] proved the $(1 - 1/e)$ guarantee for greedy maximisation of monotone submodular functions, which include the coverage objective. Feige [4] showed that this constant is the best possible for maximum coverage unless P = NP. Minoux [2] introduced the accelerated ("lazy") greedy algorithm that uses old gains as upper bounds. Leskovec et al. [5] later applied the same idea, as CELF, to sensor placement in networks and reported large speedups over plain greedy. Lazy evaluation and swap-based local search are established techniques; this study's contribution is their combination and a measured evaluation, not a new algorithm.

## 6. Experimental Method

**Instances.** This track generates its own coverage matrices, independently of the other tracks. Populations are lognormal, rounded and clipped to 1–2000. There are four kinds of instance:

- **Random:** each site covers each centre independently with a fixed probability (0.1 in E1, 0.05 in E2/E3).
- **Overlapping clusters:** 30% of the centres form six clusters with 4× the population. Each site covers about half of one or two clusters plus a few scattered centres, so many sites compete for the same valuable centres.
- **Tie-heavy (tests only):** populations in {1, 2, 3}, or all equal to 1, so that equal gains are common.
- **Hand-built, with known answers:**
  - the plan's 3×6 example: Greedy 5, optimum 6;
  - a "greedy trap" family: one site covering half of two blocks plus one extra centre, against two sites covering one whole block each. Greedy reaches $3t/2 + 1$ of the optimum $2t$; one swap reaches $2t$.

Ten degenerate cases complete the test set. Together they cover:

- $k = 0$ and $k \ge m$;
- an empty site, an unreachable centre, and all sites empty;
- zero populations, all-zero populations, identical sites, and a centre shared by two sites (double counting);
- $m = 0$ and $n = 0$.

**Experiments.**

| ID | Question | Configuration |
|---|---|---|
| E1 | How close are the methods to the optimum? (RQ2, RQ4) | $m \in \{10, 15, 20\}$, $n = 100$, $k \in \{3, 4, 5\}$, random and overlapping, 20 seeds: 360 instances, plus the 2 hand-built instances. The optimum comes from an independent brute force over all $\binom{m}{k}$ placements. |
| E2 | How many gain evaluations does lazy evaluation save? (RQ3) | $m \in \{20, 50, 100\}$, $n \in \{100, 500\}$, $k \in \{3, 5, 10\}$, random and overlapping, 5 seeds: 180 instances |
| E3 | What does local search add, and at what cost? (RQ4, RQ5) | The E2 instances. Also local search alone from the Lazy Greedy solution, and LG-LS with $L = 100$ to test whether the default $L = 10$ ever binds. |

**Measurement.** Each call is timed with `time.perf_counter()`. Calls under 100 ms are repeated five times and the median is reported. Instance generation and the brute-force optimum are not timed, and nothing is printed during a timed call. All runs used one machine: Windows 11, AMD64 with 16 logical CPUs, Python 3.11.5 and NumPy 1.26.4, recorded in `results/environment.json`. These runtimes are not comparable with Study 3's, which used a different machine; speed comparisons across tracks come only from the integrated benchmark (Section 8).

**Metrics.**

- **Approximation ratio:** objective divided by the brute-force optimum. N/A if the optimum is 0, which never happened in E1.
- **Coverage:** objective divided by total population.
- **Hybrid improvement:** LG-LS objective minus the Lazy Greedy objective, also given in percentage points (pp) of total population.
- **Lazy-evaluation efficiency:** the number of marginal-gain evaluations.

## 7. Results

### 7.1 Approximation Quality (E1, Figure 1)

![Figure 1](../study_2_greedy_hybrid/results/figures/fig1_approximation_quality.png)

*Figure 1. Objective as a percentage of the exact optimum for 360 small instances (20 seeds per $m$ and instance type, $k \in \{3, 4, 5\}$). Greedy and Lazy Greedy select identical sets and share one box. The number below each box is the share of instances solved optimally.*

| Instances | Greedy optimal | Greedy worst | LG-LS optimal | LG-LS worst | Share of greedy's total gap closed by LG-LS |
|---|---|---|---|---|---|
| Random (180) | 134 (74.4%) | 93.5% | 165 (91.7%) | 95.6% | 77.5% |
| Overlapping (180) | 125 (69.4%) | 93.7% | 155 (86.1%) | 93.7% | 55.1% |
| All (360) | 259 (71.9%) | 93.5% | 320 (88.9%) | 93.7% | 64.8% |

- **Greedy is close to optimal on these instances.** Its mean ratio is 99.41% and its worst 93.5%, far above the 63.2% worst-case guarantee. Its share of optimal solutions falls as $m$ grows: 83% and 92% at $m = 10$, against 58% and 60% at $m = 20$ (random and overlapping).
- **Local search fixes most of greedy's misses.** Greedy was suboptimal on 101 instances. LG-LS improved 68 of them and reached the optimum on 61. The mean ratio rose to 99.79%.
- **LG-LS is not exact.** On 40 instances it stopped at a 1-swap local optimum below the optimum: 33 with no improving swap at all, 7 after a partial improvement. The worst overlapping instance (93.7%) was not improved at all.
- **Hand-built cases.** Greedy reaches 83.3% on the plan example and 80.0% on the greedy trap ($t = 10$). One swap brings LG-LS to the optimum on both.

### 7.2 Lazy Evaluation (E2, Figure 2a)

![Figure 2](../study_2_greedy_hybrid/results/figures/fig2_lazy_and_local_search.png)

*Figure 2. (a) Marginal-gain evaluations to select $k = 10$ sites, every instance shown, with the median saving of Lazy Greedy. (b) Coverage gain over Lazy Greedy after each accepted swap, for the 53 instances with at least one improving swap.*

Lazy Greedy selected the same sites as Greedy on **all 180 instances**, as Proposition 2 predicts. The tests confirm the same on 275 further instances, including tie-heavy ones.

| $m$ | $k$ | Greedy evaluations | Lazy evaluations (median) | Evaluations saved, median (range) | Runtime speedup (median) |
|---|---|---|---|---|---|
| 20 | 3 | 57 | 24.5 | 57% (39–60%) | 1.63× |
| 20 | 5 | 90 | 34 | 62% (47–69%) | 1.92× |
| 20 | 10 | 155 | 52 | 66% (54–75%) | 2.17× |
| 50 | 3 | 147 | 62 | 58% (48–65%) | 1.78× |
| 50 | 5 | 240 | 80.5 | 66% (54–75%) | 2.02× |
| 50 | 10 | 455 | 117.5 | 74% (61–80%) | 2.68× |
| 100 | 3 | 297 | 119 | 60% (45–65%) | 1.68× |
| 100 | 5 | 490 | 165 | 66% (52–76%) | 2.11× |
| 100 | 10 | 955 | 229 | 76% (64–83%) | 3.11× |

- **The saving grows with $k$ and $m$.** Greedy re-evaluates almost every site in every round. Lazy Greedy pays $m$ evaluations in the first round and then only a few per round: about 14 per round at $m = 100$, $k = 10$.
- **Overlap reduces the saving.** The median saving was 69.7% on random instances but 56.7% on overlapping ones. When sites overlap heavily, one selection sharply lowers the gains of many other sites, so more stored bounds are out of date and must be recomputed.
- **Fewer evaluations translate into time, but not one-for-one.** The runtime speedup (1.6–3.1×) is smaller than the reduction in evaluations because of the heap operations and Python overhead per round.

### 7.3 Local Search (E3, Figures 2b and 3)

![Figure 3](../study_2_greedy_hybrid/results/figures/fig3_improvement_heatmap.png)

*Figure 3. Mean coverage gain of LG-LS over Lazy Greedy, in percentage points of total population, and the number of improved instances out of 10 for each $(m, k)$.*

- **How often it helps.** LG-LS improved **42 of 90 overlapping** instances and **11 of 90 random** ones. Among the improved instances, the median gain was 1.36 pp (max 5.81 pp) on overlapping and 0.50 pp (max 2.21 pp) on random instances.
- **Where it helps.** Gains concentrate where greedy is most likely to go wrong: overlapping instances with larger $m$ and $k$. The mean gain was above 1 pp for overlapping instances with $m \ge 50$ and $k \ge 5$, and for $m = 100$, $k = 3$. With random coverage at $m = 20$, there was almost no gain.
- **How many swaps.** Most searches end quickly:

  | Accepted swaps | 0 | 1 | 2 | 3 | 4 | 5 | 7 |
  |---|---|---|---|---|---|---|---|
  | Instances | 127 | 24 | 16 | 6 | 3 | 3 | 1 |

  The cap $L = 10$ was never reached, and raising it to 100 changed no result.
- **What it costs.** LG-LS took a median 2.1× the time of Lazy Greedy alone, between 1.55× ($m = 100$, $k = 3$) and 2.87× ($m = 20$, $k = 10$). In absolute terms the local search phase took a median 0.36 ms and at most 6.2 ms, and LG-LS as a whole at most 8.7 ms. The relative overhead falls as $m$ grows at fixed $k$, because Lazy Greedy's own cost grows with $m$ as well.

## 8. Cross-Track Results

The integrated benchmark (`comparative_evaluation/benchmark.py`, method in Member 3's Section 7) ran every method on Member 1's six graph-derived instances on one machine, the same one as E1–E3:

- the instances have 50–400 road-network vertices, $m = 10$–$80$ candidate sites, $n = 50$–$400$ centres and $k = 3$–$10$;
- coverage was derived from Dijkstra travel times.

The benchmark timed every call itself and re-scored every answer with one shared evaluator. No row was flagged.

Every instance has a proven optimum. The ILP proved optimality on all six. Exhaustive search ran on the four instances with $\binom{m}{k} \le 2\times10^6$ and agreed with the ILP on each; it was skipped on the two larger ones.

| Instance | $m$ | $n$ | $k$ | Greedy = Lazy (% of opt.) | LG-LS (% of opt.) | Evaluations Greedy / Lazy | Lazy (ms) | LG-LS (ms) | ILP (ms) | Exhaustive (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| V50 sparse | 10 | 50 | 3 | 100.0 | 100.0 | 27 / 16 | 0.122 | 0.250 | 5.19 | 1.74 |
| V75 sparse | 15 | 75 | 3 | 98.5 | **100.0** | 42 / 19 | 0.115 | 0.379 | 6.23 | 6.12 |
| V100 sparse | 20 | 100 | 4 | 96.0 | **100.0** | 74 / 32 | 0.176 | 0.617 | 6.02 | 66.11 |
| V100 dense | 20 | 100 | 4 | 100.0 | 100.0 | 74 / 38 | 0.203 | 0.460 | 5.76 | 67.15 |
| V300 sparse | 60 | 300 | 5 | 98.3 | 98.3 | 290 / 107 | 0.499 | 0.810 | 14.63 | skipped |
| V400 dense | 80 | 400 | 10 | 98.9 | **99.9** | 755 / 248 | 1.098 | 2.882 | 32.20 | skipped |

*Bold: LG-LS improved on Lazy Greedy. Runtimes are medians of 5 repeats. The evaluation counts cover greedy selection only. For LG-LS the benchmark's `marginal_evaluations` column also counts only its Lazy Greedy phase; the swaps scored by local search are reported separately in Study 2 (`swap_evaluations`) and are not in the benchmark CSV. The full rows, including LP bounds and coverage, are in `comparative_evaluation/results/benchmark.csv`, with the machine and commit in `comparative_evaluation/results/environment.json`. The runtime-versus-quality figure is in Member 3's section.*

- **The Study 2 findings hold on graph-derived instances.**
  - Lazy Greedy matched Greedy on all six instances and saved 41–67% of the gain evaluations, again more for larger $m$ and $k$.
  - Greedy was optimal on 2 of 6 instances, with a worst case of 96.0%.
  - LG-LS improved 3 instances, by 0.87–2.99 percentage points of coverage. It reached the optimum on 4 of 6, and its worst case was 98.3%.
  - On V300 it stopped at a 1-swap local optimum, 1.7% below the optimum, as in E1.
- **Speed against the exact methods.** On these instances the ILP was 10–21× slower than LG-LS and 28–54× slower than Lazy Greedy, while finding the optimum every time. Exhaustive search grew from 1.7 ms ($m = 10$) to about 67 ms ($m = 20$, $k = 4$) and was infeasible beyond that.
- **Saturation.** On the two largest instances the optimum covers 92.0% (V300) and 99.7% (V400) of the population. With almost everyone covered, there is little room for the methods to differ, which is why Greedy already reaches 98.3–98.9% there.
- **Scale.** All six instances are small enough for the ILP to finish in under 35 ms. Member 3's E3 shows the ILP reaching its time limit at $m \ge 200$ on overlapping instances. The benchmark contains no instance of that size, so it cannot show where the approximate methods become the only practical option.

## 9. Discussion

- **RQ2: How closely does greedy approach the optimum?** On these synthetic instances very closely: optimal on 72% of the small instances, never below 93.5%. The 63.2% guarantee is a worst case reached only by special constructions. Even the hand-built traps stay at 80–83%. Greedy's share of optimal answers fell as the number of candidate sites grew, so larger instances leave more room for improvement.
- **RQ3: Does Lazy Greedy reduce redundant work without changing the answer?** Yes. It made identical selections in every case, as Proposition 2 requires, and saved 57–76% of gain evaluations (median per configuration), with larger savings for larger budgets and more sites. The saving is smaller when coverage sets overlap heavily.
- **RQ4: Does local search improve the Lazy Greedy solution?** Often on overlapping instances (47%), rarely on random ones (12%), and never makes it worse. On small instances it closed 65% of greedy's total gap to the optimum, but it remained suboptimal on 40 of 360 instances because it can stop at a 1-swap local optimum.
- **RQ5: Is the extra cost justified?** At these sizes the cost is about 2× Lazy Greedy's runtime, but under 9 ms in every case. The gain is zero on most random instances and up to 5.8 pp of total population on overlapping ones. When sites compete for the same dense areas, which is the realistic case for emergency facilities, the extra milliseconds buy a measurable coverage gain. Where coverage sets barely overlap, plain Lazy Greedy is usually already optimal. On the graph-derived benchmark (Section 8), LG-LS raised coverage on 3 of 6 instances (by up to 3.0 percentage points) and reached the optimum on 4. It cost under 2.9 ms, still 10–21× less than the ILP. On instances this small the ILP is fast enough to give the exact answer, so local search pays off mainly where exact methods stop being practical. This benchmark does not cover that size range.

## 10. Limitations

- **Synthetic instances.** The instances in this track are generated directly as matrices, not derived from road networks. The graph-derived comparison (Section 8) has only six instances, all small enough for the ILP, so it confirms the trends rather than measuring them precisely.
- **Small exact comparisons.** Exact optima were computed by brute force only up to $m = 20$, $k = 5$. For larger instances, E3 measures improvement over Lazy Greedy, not distance from the optimum.
- **Python overheads.** All three methods are pure Python with NumPy, and runtimes are under 10 ms, so timings of a few tenths of a millisecond are near the noise level. Evaluation counts are the more reliable efficiency measure.
- **Restricted local search.** The search uses only single swaps with best improvement. Multi-swap neighbourhoods or restarts might escape the local optima seen in E1, but they are outside the project scope.
- **Adversarial instances.** No instance tested Lazy Greedy's worst case, where every bound must be recomputed in every round.

## References

*Check each reference against the original source before submission.*

[1] G. L. Nemhauser, L. A. Wolsey, and M. L. Fisher, "An analysis of approximations for maximizing submodular set functions—I," *Mathematical Programming*, vol. 14, pp. 265–294, 1978.

[2] M. Minoux, "Accelerated greedy algorithms for maximizing submodular set functions," in *Optimization Techniques*, Lecture Notes in Control and Information Sciences, vol. 7, Springer, 1978, pp. 234–243, doi: 10.1007/BFb0121195. *(Page numbers still to be checked.)*

[3] R. Church and C. ReVelle, "The maximal covering location problem," *Papers of the Regional Science Association*, vol. 32, no. 1, pp. 101–118, 1974.

[4] U. Feige, "A threshold of ln n for approximating set cover," *Journal of the ACM*, vol. 45, no. 4, pp. 634–652, 1998.

[5] J. Leskovec, A. Krause, C. Guestrin, C. Faloutsos, J. VanBriesen, and N. Glance, "Cost-effective outbreak detection in networks," in *Proc. 13th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2007, pp. 420–429.
