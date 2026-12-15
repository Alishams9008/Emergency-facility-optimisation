"""Experiments for Study 3 (LP relaxation and ILP).

    E1  Validation: ILP and LP against an independent brute-force optimum.
    E2  Main study: LP upper bound vs ILP objective and solver status across
        instance sizes, budgets, densities and instance types.
    E3  Solver scaling: LP and ILP runtime as the instance grows.
    E4  Incumbent vs certificate: short time limits on hard instances, to
        show a feasible incumbent next to its certified upper bound. Each
        ILP run is repeated 3 times, because results at a time limit depend
        on timing and vary between runs.
    E5  Formulation: the default ILP (only x integer) against the textbook
        ILP (x and y integer) on the same hard instances.

Run from this directory:

    python experiments.py                 # all experiments, full settings
    python experiments.py --only E1 E2    # a subset
    python experiments.py --quick         # small pilot run (a few minutes)

Each experiment writes results/<id>.csv with one row per (instance,
algorithm). Rows are flushed as they are produced, so an interrupted run
keeps everything measured so far. results/environment.json records the
software versions, hardware and git commit.

Runtime excludes model construction (``build_ms`` is recorded separately).
Fast solves are repeated and the median is reported (see ``timed``).
``--quick`` writes to results/pilot/ so pilot runs never mix with real ones.

``certified_ub`` is the tightest bound available for the instance,
min(LP bound, ILP dual bound); in E4 it is per ILP run. Use it for
"at least X% of optimal" statements when the ILP is not proven optimal.

``mip_gap`` is HiGHS's raw reported value, kept for reference only. Its
definition does not always match (upper_bound - objective) / objective, so
the analysis computes the gap from ``objective`` and ``upper_bound``.
Nothing is printed or plotted inside a timed region.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

import generate_data as gd
from algorithms import certified_upper_bound, evaluate, solve_ilp, solve_lp

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

COLUMNS = [
    "experiment", "instance_id", "instance_type", "seed", "m", "n", "k",
    "density", "total_weight", "algorithm", "runtime_ms", "build_ms",
    "repeats", "objective", "status", "upper_bound", "certified_ub",
    "mip_gap",
    "node_count", "n_fractional", "time_limit_s", "run",
]

# A solve faster than this is repeated, and the median runtime is reported.
FAST_MS = 100.0
MAX_REPEATS = 5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def timed(fn, *args, **kwargs):
    """Run a solver; repeat fast ones and keep the median runtime.

    The solvers are deterministic, so the result of the last run is kept and
    only ``runtime_ms`` is replaced by the median over all runs.
    """
    result = fn(*args, **kwargs)
    times = [result["runtime_ms"]]
    if result["runtime_ms"] < FAST_MS:
        for _ in range(MAX_REPEATS - 1):
            result = fn(*args, **kwargs)
            times.append(result["runtime_ms"])
    result["runtime_ms"] = statistics.median(times)
    result["repeats"] = len(times)
    return result


def instance_id(exp, meta):
    density = meta.get("density")
    d = f"_d{density:g}" if density is not None else ""
    return (f"{exp}_{meta['instance_type']}_m{meta['m']}_n{meta['n']}"
            f"_k{meta['k']}{d}_s{meta.get('seed', 'na')}")


def make_row(exp, meta, W, result, time_limit=None, certified_ub=None,
             run=None):
    def clean(v):
        return "" if v is None else v
    return {
        "experiment": exp,
        "instance_id": instance_id(exp, meta),
        "instance_type": meta["instance_type"],
        "seed": clean(meta.get("seed")),
        "m": meta["m"], "n": meta["n"], "k": meta["k"],
        "density": clean(meta.get("density")),
        "total_weight": int(np.sum(W)),
        "algorithm": result["algorithm"],
        "runtime_ms": round(result["runtime_ms"], 4),
        "build_ms": clean(result.get("build_ms") and
                          round(result["build_ms"], 4)),
        "repeats": result.get("repeats", 1),
        "objective": clean(result.get("objective")),
        "status": result["status"],
        "upper_bound": clean(result.get("upper_bound")),
        "certified_ub": clean(certified_ub),
        "mip_gap": clean(result.get("mip_gap")),
        "node_count": clean(result.get("node_count")),
        "n_fractional": clean(result.get("n_fractional")),
        "time_limit_s": clean(time_limit),
        "run": clean(run),
    }


class CsvLog:
    """CSV writer that flushes every row."""

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=COLUMNS)
        self.writer.writeheader()
        self.path = path
        self.rows = 0

    def write(self, row):
        self.writer.writerow(row)
        self.file.flush()
        self.rows += 1

    def close(self):
        self.file.close()


def run_lp_ilp(exp, log, A, W, k, meta, time_limit):
    """Solve one instance with LP and ILP and log both rows."""
    lp = timed(solve_lp, A, W, k)
    ilp = timed(solve_ilp, A, W, k, time_limit=time_limit)
    cert = certified_upper_bound(lp["upper_bound"], ilp["upper_bound"])
    log.write(make_row(exp, meta, W, lp, certified_ub=cert))
    log.write(make_row(exp, meta, W, ilp, time_limit, certified_ub=cert))
    return lp, ilp


def progress(exp, i, total, meta, lp, ilp):
    d = meta.get("density")
    kind = meta["instance_type"] + (f"(d={d:g})" if d is not None else "")
    ilp_ub = ilp["upper_bound"]
    ilp_ub = "-" if ilp_ub is None else f"{ilp_ub:.0f}"
    print(f"[{exp} {i}/{total}] {kind:<22} m={meta['m']:<4}"
          f" n={meta['n']:<5} k={meta['k']:<3} seed={meta.get('seed')}"
          f" | {ilp['algorithm']} {ilp['status']:<10} obj={ilp['objective']} ub={ilp_ub}"
          f" {ilp['runtime_ms']:8.1f} ms"
          f" | LP ub={lp['upper_bound']:.1f} {lp['runtime_ms']:7.1f} ms",
          flush=True)


def make_instance(itype, m, n, k, seed, density=None):
    if itype == "random_uniform":
        return gd.random_uniform(m, n, k, density=density, seed=seed)
    if itype == "overlapping":
        return gd.overlapping(m, n, k, seed=seed)
    raise ValueError(itype)


def brute_force(A, W, k):
    m = A.shape[0]
    return max(evaluate(A, W, c)
               for c in itertools.combinations(range(m), min(k, m)))


# ---------------------------------------------------------------------------
# E1: validation against brute force
# ---------------------------------------------------------------------------

def experiment_e1(quick, time_limit):
    """ILP must equal the brute-force optimum; LP must not be below it."""
    exp = "E1"
    log = CsvLog(RESULTS / "E1_validation.csv")
    cases = []
    for name in ("plan_example", "fano_plane"):
        cases.append(getattr(gd, name)())
    for A, W, k, meta in gd.edge_case_instances().values():
        cases.append((A, W, k, meta))
    sizes = [(10, 50), (12, 60), (15, 80)]
    seeds = range(2) if quick else range(5)
    for (m, n), k, seed in itertools.product(sizes, (2, 3, 4), seeds):
        for itype, density in (("random_uniform", 0.1), ("overlapping", None)):
            cases.append(make_instance(itype, m, n, k, seed, density))

    failures = 0
    for i, (A, W, k, meta) in enumerate(cases, 1):
        t0 = time.perf_counter()
        exact = brute_force(A, W, k)
        bf_ms = (time.perf_counter() - t0) * 1000.0
        lp, ilp = run_lp_ilp(exp, log, A, W, k, meta, time_limit)
        log.write(make_row(exp, meta, W, {
            "algorithm": "BruteForce", "runtime_ms": bf_ms,
            "objective": exact, "status": "optimal", "upper_bound": exact},
            certified_ub=exact))
        ok = (ilp["status"] == "optimal" and ilp["objective"] == exact
              and lp["upper_bound"] >= exact - 1e-6 * max(1, exact))
        if not ok:
            failures += 1
            print(f"  VALIDATION FAILURE: {instance_id(exp, meta)} "
                  f"brute={exact} ilp={ilp['objective']} "
                  f"lp={lp['upper_bound']}", flush=True)
    log.close()
    print(f"E1: {len(cases)} instances, {failures} failures -> {log.path}")
    return failures


# ---------------------------------------------------------------------------
# E2: LP bound vs ILP objective across configurations (main study)
# ---------------------------------------------------------------------------

def experiment_e2(quick, time_limit):
    exp = "E2"
    log = CsvLog(RESULTS / "E2_bound_vs_objective.csv")
    if quick:
        sizes, budgets, seeds = [(20, 100), (50, 300)], (3, 5), range(2)
    else:
        sizes, budgets, seeds = [(20, 100), (50, 300), (100, 500)], \
            (3, 5, 10), range(5)
    types = [("random_uniform", 0.05), ("random_uniform", 0.15),
             ("overlapping", None)]
    configs = list(itertools.product(sizes, budgets, types, seeds))
    for i, ((m, n), k, (itype, density), seed) in enumerate(configs, 1):
        A, W, k, meta = make_instance(itype, m, n, k, seed, density)
        lp, ilp = run_lp_ilp(exp, log, A, W, k, meta, time_limit)
        progress(exp, i, len(configs), meta, lp, ilp)
    log.close()
    print(f"E2: {len(configs)} instances -> {log.path}")


# ---------------------------------------------------------------------------
# E3: solver scaling
# ---------------------------------------------------------------------------

def experiment_e3(quick, time_limit):
    exp = "E3"
    log = CsvLog(RESULTS / "E3_scaling.csv")
    ms = (50, 100) if quick else (50, 100, 200, 400)
    seeds = range(2) if quick else range(3)
    configs = list(itertools.product(ms, seeds))
    for i, (m, seed) in enumerate(configs, 1):
        A, W, k, meta = gd.overlapping(m, 5 * m, 10, seed=seed)
        lp, ilp = run_lp_ilp(exp, log, A, W, k, meta, time_limit)
        progress(exp, i, len(configs), meta, lp, ilp)
    log.close()
    print(f"E3: {len(configs)} instances -> {log.path}")


# ---------------------------------------------------------------------------
# E4: incumbent vs certified bound under short time limits
# ---------------------------------------------------------------------------

def experiment_e4(quick, _time_limit):
    exp = "E4"
    log = CsvLog(RESULTS / "E4_incumbent_vs_bound.csv")
    if quick:
        sizes, budgets, limits, seeds = [(200, 1000)], (10,), (1.0,), range(1)
        runs = 2
    else:
        sizes, budgets, limits, seeds = [(200, 1000), (400, 2000)], \
            (10, 20), (1.0, 5.0), range(3)
        runs = 3
    configs = list(itertools.product(sizes, budgets, seeds))
    total = len(configs) * len(limits) * runs
    i = 0
    for (m, n), k, seed in configs:
        A, W, k, meta = gd.overlapping(m, n, k, seed=seed)
        lp = timed(solve_lp, A, W, k)
        log.write(make_row(exp, meta, W, lp,
                           certified_ub=lp["upper_bound"]))
        for limit in limits:
            for run in range(1, runs + 1):
                i += 1
                # Independent runs, not timing repeats: each is logged.
                ilp = solve_ilp(A, W, k, time_limit=limit)
                cert = certified_upper_bound(lp["upper_bound"],
                                             ilp["upper_bound"])
                log.write(make_row(exp, meta, W, ilp, limit,
                                   certified_ub=cert, run=run))
                progress(exp, i, total, meta, lp, ilp)
    log.close()
    print(f"E4: {total} ILP runs -> {log.path}")


# ---------------------------------------------------------------------------
# E5: ILP formulation (only x integer vs x and y integer)
# ---------------------------------------------------------------------------

def experiment_e5(quick, time_limit):
    """Same instances, same time limit, two formulations with equal optimum.

    Instances are the hardest families from E2/E3: dense random coverage
    and large overlapping instances.
    """
    exp = "E5"
    log = CsvLog(RESULTS / "E5_formulation.csv")
    if quick:
        families = [("random_uniform", 50, 300, 5, 0.15)]
        seeds = range(1)
    else:
        families = [("random_uniform", m, n, k, 0.15)
                    for m, n in ((50, 300), (100, 500)) for k in (3, 5, 10)]
        families += [("overlapping", 100, 500, 10, None),
                     ("overlapping", 200, 1000, 10, None)]
        seeds = range(3)
    configs = list(itertools.product(families, seeds))
    for i, ((itype, m, n, k, density), seed) in enumerate(configs, 1):
        A, W, k, meta = make_instance(itype, m, n, k, seed, density)
        lp = timed(solve_lp, A, W, k)
        x_only = timed(solve_ilp, A, W, k, time_limit=time_limit)
        xy = timed(solve_ilp, A, W, k, time_limit=time_limit,
                   y_integer=True)
        cert = certified_upper_bound(lp["upper_bound"], x_only["upper_bound"],
                                     xy["upper_bound"])
        log.write(make_row(exp, meta, W, lp, certified_ub=cert))
        for res in (x_only, xy):
            log.write(make_row(exp, meta, W, res, time_limit,
                               certified_ub=cert))
        progress(exp, i, len(configs), meta, lp, x_only)
        progress(exp, i, len(configs), meta, lp, xy)
    log.close()
    print(f"E5: {len(configs)} instances x 2 formulations -> {log.path}")


# ---------------------------------------------------------------------------
# Environment record
# ---------------------------------------------------------------------------

def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE,
                             capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=HERE,
                               capture_output=True, text=True, timeout=5)
        commit = out.stdout.strip() or None
        return commit, bool(dirty.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None, None


def write_environment(args):
    commit, dirty = git_commit()
    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "git_commit": commit,
        "git_dirty": dirty,
        "arguments": vars(args),
        "fast_ms_threshold": FAST_MS,
        "max_repeats": MAX_REPEATS,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "environment.json", "w") as f:
        json.dump(env, f, indent=2)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

EXPERIMENTS = {"E1": experiment_e1, "E2": experiment_e2,
               "E3": experiment_e3, "E4": experiment_e4,
               "E5": experiment_e5}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=list(EXPERIMENTS),
                        default=list(EXPERIMENTS),
                        help="experiments to run (default: all)")
    parser.add_argument("--quick", action="store_true",
                        help="small pilot configuration")
    parser.add_argument("--time-limit", type=float, default=10.0,
                        help="ILP time limit in seconds for E1-E3 "
                             "(E4 uses its own limits)")
    args = parser.parse_args(argv)

    global RESULTS
    if args.quick:
        RESULTS = HERE / "results" / "pilot"  # never mixed with real runs
    write_environment(args)
    failures = 0
    for name in args.only:
        t0 = time.perf_counter()
        result = EXPERIMENTS[name](args.quick, args.time_limit)
        if name == "E1":
            failures = result
        print(f"{name} finished in {time.perf_counter() - t0:.1f} s\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
