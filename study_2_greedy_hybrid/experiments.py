"""Experiments for Study 2 (Conventional Greedy, Lazy Greedy, LG-LS).

    E1  Approximation quality (RQ2, RQ4): every method against an independent
        brute-force optimum on small instances, plus the hand-built cases.
    E2  Lazy evaluation (RQ3): marginal-gain evaluations and runtime of
        Greedy vs Lazy Greedy, and whether their selections are identical.
    E3  Local search (RQ4, RQ5): improvement of LG-LS over its Lazy Greedy
        start, number of accepted swaps, and the extra runtime it costs.
        Uses the same instances as E2. ``LS_phase`` rows time the local
        search alone, started from the Lazy Greedy solution; ``LG-LS_L100``
        rows raise the swap cap from 10 to 100 to check whether the default
        cap ever binds.

Run from this directory:

    python experiments.py                 # all experiments (a few minutes)
    python experiments.py --only E1       # a subset
    python experiments.py --quick         # pilot -> results/pilot/

Each experiment writes results/<id>.csv with one row per (instance,
algorithm), flushed row by row. results/environment.json records software
versions, hardware and the git commit.

Timing: every call is timed externally with time.perf_counter. A call under
100 ms is repeated up to 5 times and the median is kept (all methods are
deterministic, so only the runtime changes). Nothing is printed inside a
timed region. Instance generation and the brute-force optimum are not timed.
"""

from __future__ import annotations

import argparse
import csv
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

import generate_data as gd
from algorithms import (brute_force_optimum, greedy, lazy_greedy, lg_ls,
                        local_search)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

FAST_MS = 100.0
MAX_REPEATS = 5
SWAP_CAP = 10

COLUMNS = [
    "experiment", "instance_id", "instance_type", "seed", "m", "n", "k",
    "density", "total_weight", "algorithm", "runtime_ms", "repeats",
    "objective", "coverage_pct", "optimum", "ratio",
    "marginal_evaluations", "swap_evaluations", "swaps_accepted",
    "hit_swap_cap", "initial_objective", "improvement", "improvement_pp",
    "same_selection_as_greedy", "n_selected", "selected", "trace",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def timed(fn, *args, **kwargs):
    """Return (result, median runtime in ms, number of runs)."""
    times, result = [], None
    for _ in range(MAX_REPEATS):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        times.append((time.perf_counter() - t0) * 1000.0)
        if times[0] >= FAST_MS:
            break
    return result, statistics.median(times), len(times)


def instance_id(exp, meta):
    d = meta.get("density")
    dens = f"_d{d:g}" if d is not None else ""
    seed = meta.get("seed", "na")
    return (f"{exp}_{meta['instance_type']}_m{meta['m']}_n{meta['n']}"
            f"_k{meta['k']}{dens}_s{seed}")


def pct(num, den):
    return "" if not den else round(100.0 * num / den, 6)


class CsvLog:
    """CSV writer that flushes every row."""

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=COLUMNS)
        self.writer.writeheader()

    def write(self, row):
        self.writer.writerow({c: row.get(c, "") for c in COLUMNS})
        self.file.flush()

    def close(self):
        self.file.close()


def base_row(exp, meta, W):
    return {"experiment": exp, "instance_id": instance_id(exp, meta),
            "instance_type": meta["instance_type"],
            "seed": meta.get("seed", ""), "m": meta["m"], "n": meta["n"],
            "k": meta["k"], "density": meta.get("density", ""),
            "total_weight": int(np.sum(W))}


def result_row(base, name, result, ms, reps, total, optimum=None,
               greedy_sel=None):
    row = dict(base, algorithm=name, runtime_ms=round(ms, 5), repeats=reps,
               objective=result["objective"],
               coverage_pct=pct(result["objective"], total),
               n_selected=len(result["selected"]),
               selected=" ".join(map(str, result["selected"])),
               marginal_evaluations=result.get("marginal_evaluations", ""))
    if optimum is not None:
        row["optimum"] = optimum
        row["ratio"] = "" if optimum == 0 else \
            round(result["objective"] / optimum, 8)
    if greedy_sel is not None:
        row["same_selection_as_greedy"] = result["selected"] == greedy_sel
    if "initial_objective" in result:
        imp = result["objective"] - result["initial_objective"]
        row.update(initial_objective=result["initial_objective"],
                   improvement=imp, improvement_pp=pct(imp, total),
                   swaps_accepted=len(result["swaps"]),
                   swap_evaluations=result["swap_evaluations"],
                   hit_swap_cap=result["hit_swap_cap"],
                   trace=" ".join(map(str, result["trace"])))
    return row


def run_methods(exp, A, W, k, meta, log, optimum=None, extra=False):
    """Run Greedy, Lazy Greedy and LG-LS (and, if ``extra``, the LS phase
    alone and LG-LS with a higher swap cap) on one instance."""
    base = base_row(exp, meta, W)
    total = int(np.sum(W))
    g, ms, reps = timed(greedy, A, W, k)
    log.write(result_row(base, "Greedy", g, ms, reps, total, optimum))
    lz, ms, reps = timed(lazy_greedy, A, W, k)
    log.write(result_row(base, "LazyGreedy", lz, ms, reps, total, optimum,
                         greedy_sel=g["selected"]))
    h, ms, reps = timed(lg_ls, A, W, k, max_swaps=SWAP_CAP)
    log.write(result_row(base, "LG-LS", h, ms, reps, total, optimum))
    if extra:
        ls, ms, reps = timed(local_search, A, W, k, lz["selected"],
                             max_swaps=SWAP_CAP)
        log.write(result_row(base, "LS_phase", ls, ms, reps, total,
                             optimum))
        h100, ms, reps = timed(lg_ls, A, W, k, max_swaps=100)
        log.write(result_row(base, "LG-LS_L100", h100, ms, reps, total,
                             optimum))
    return g, lz, h


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def e1(out, quick):
    """Quality against the brute-force optimum on small instances."""
    ms_ = (10, 15) if quick else (10, 15, 20)
    ks = (3, 4) if quick else (3, 4, 5)
    seeds = range(3) if quick else range(20)
    log = CsvLog(out / "E1_quality.csv")
    count = 0
    for name, (A, W, k, meta) in gd.hand_built().items():
        opt = brute_force_optimum(A, W, k)["objective"]
        run_methods("E1", A, W, k, meta, log, optimum=opt)
        count += 1
    for m in ms_:
        for k in ks:
            for seed in seeds:
                for A, W, kk, meta in (
                        gd.random_uniform(m, 100, k, 0.1, seed),
                        gd.overlapping(m, 100, k, seed)):
                    opt = brute_force_optimum(A, W, kk)["objective"]
                    run_methods("E1", A, W, kk, meta, log, optimum=opt)
                    count += 1
    log.close()
    print(f"E1: {count} instances")


def e2_e3(out, quick):
    """Lazy evaluation (E2) and local search (E3) on the same instances."""
    ms_ = (20, 50) if quick else (20, 50, 100)
    ns = (100,) if quick else (100, 500)
    ks = (3, 5) if quick else (3, 5, 10)
    seeds = range(2) if quick else range(5)
    log2 = CsvLog(out / "E2_lazy.csv")
    log3 = CsvLog(out / "E3_local_search.csv")
    count = 0
    for m in ms_:
        for n in ns:
            for k in ks:
                for seed in seeds:
                    for A, W, kk, meta in (
                            gd.random_uniform(m, n, k, 0.05, seed),
                            gd.overlapping(m, n, k, seed)):
                        run_methods("E2", A, W, kk, meta, log2)
                        run_methods("E3", A, W, kk, meta, log3, extra=True)
                        count += 1
    log2.close()
    log3.close()
    print(f"E2/E3: {count} instances")


# ---------------------------------------------------------------------------
# Environment record
# ---------------------------------------------------------------------------

def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def write_environment(out, args):
    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", ".")),
        "arguments": vars(args),
        "swap_cap": SWAP_CAP,
        "fast_ms_threshold": FAST_MS,
        "max_repeats": MAX_REPEATS,
    }
    (out / "environment.json").write_text(json.dumps(env, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", choices=["E1", "E2", "E3"],
                        default=["E1", "E2", "E3"])
    parser.add_argument("--quick", action="store_true",
                        help="small pilot run written to results/pilot/")
    args = parser.parse_args(argv)
    out = RESULTS / "pilot" if args.quick else RESULTS
    out.mkdir(parents=True, exist_ok=True)
    write_environment(out, args)
    t0 = time.perf_counter()
    if "E1" in args.only:
        e1(out, args.quick)
    if "E2" in args.only or "E3" in args.only:
        e2_e3(out, args.quick)
    print(f"done in {time.perf_counter() - t0:.1f} s -> {out}")


if __name__ == "__main__":
    main()
