"""Experiments for Study 1 (graph modelling and exact search).

    E1  Preprocessing scaling: time for Dijkstra from every candidate plus
        building the coverage matrix, for V in {50, 100, 200, 400}, two road
        densities, 3 seeds.  (Project plan, section 10.2.)
    E2  Exhaustive-search scaling (RQ1): runtime and number of combinations
        for m in {10, 15, 20, 25} candidates (V = 50, 75, 100, 125, so
        n = V centres), k in {3, 4}, 5 seeds.

Run from this directory:

    python experiments.py              # E1 + E2 -> results/
    python experiments.py --only E2    # a subset
    python experiments.py --quick      # small pilot -> results/pilot/
    python experiments.py --export     # common instances for the benchmark
                                       # -> ../comparative_evaluation/instances/

Timing: time.perf_counter around each call. A call under 100 ms is repeated
up to 5 times and the median is kept (the methods are deterministic, so only
the runtime changes). Nothing is printed inside a timed region. Graph
generation is not timed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import generate_data as gd
from algorithms import (candidate_distances, coverage_matrix,
                        exhaustive_search, threshold_from_percentile)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
INSTANCES = HERE.parent / "comparative_evaluation" / "instances"

FAST_MS = 100.0
MAX_REPEATS = 5
T_PERCENTILE = 15.0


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


class CsvLog:
    """Write rows one at a time, so a crash keeps everything done so far."""

    def __init__(self, path, columns):
        self.f = open(path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=columns)
        self.w.writeheader()

    def write(self, row):
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        self.f.close()


def preprocess(city, q=T_PERCENTILE):
    """The timed preprocessing step: Dijkstra from every candidate, then
    threshold and coverage matrix."""
    D = candidate_distances(city["adj"], city["candidates"])
    T = threshold_from_percentile(D, q)
    return coverage_matrix(D, T), T


# ---------------------------------------------------------------------------
# E1: preprocessing scaling
# ---------------------------------------------------------------------------

E1_COLUMNS = ["experiment", "V", "E", "density", "seed", "m", "n",
              "connected", "components", "T", "runtime_ms", "repeats",
              "dijkstra_runs", "covered_pairs", "mean_coverage_frac"]


def e1(out, quick):
    sizes = (50, 100) if quick else (50, 100, 200, 400)
    seeds = range(1) if quick else range(3)
    log = CsvLog(out / "E1_preprocessing.csv", E1_COLUMNS)
    for V in sizes:
        for density in ("sparse", "dense"):
            for seed in seeds:
                city = gd.make_city(V, density, seed)
                (A, T), ms, reps = timed(preprocess, city)
                meta = city["meta"]
                log.write({"experiment": "E1", "V": V, "E": meta["E"],
                           "density": density, "seed": seed, "m": meta["m"],
                           "n": V, "connected": meta["connected"],
                           "components": meta["components"],
                           "T": round(T, 6), "runtime_ms": round(ms, 5),
                           "repeats": reps, "dijkstra_runs": meta["m"],
                           "covered_pairs": int(A.sum()),
                           "mean_coverage_frac": round(float(A.mean()), 6)})
    log.close()


# ---------------------------------------------------------------------------
# E2: exhaustive-search scaling
# ---------------------------------------------------------------------------

E2_COLUMNS = ["experiment", "instance_id", "V", "E", "density", "seed", "m",
              "n", "k", "T", "total_weight", "runtime_ms", "repeats",
              "combinations", "expected_combinations", "recursive_calls",
              "objective", "coverage_pct", "selected"]

# V = 5 m because candidates are 20% of the nodes: m = 10, 15, 20, 25.
# The plan suggests 10-20; m = 25 is added so the growth is easier to see.
E2_SIZES = (50, 75, 100, 125)


def e2(out, quick):
    sizes = (50, 75) if quick else E2_SIZES
    seeds = range(2) if quick else range(5)
    log = CsvLog(out / "E2_exhaustive.csv", E2_COLUMNS)
    for V in sizes:
        for k in (3, 4):
            for seed in seeds:
                city = gd.make_city(V, "sparse", seed)
                A, T = preprocess(city)
                W = city["W"]
                r, ms, reps = timed(exhaustive_search, A, W, k)
                m, total = A.shape[0], int(W.sum())
                log.write({"experiment": "E2",
                           "instance_id": f"E2_V{V}_m{m}_k{k}_s{seed}",
                           "V": V, "E": city["meta"]["E"],
                           "density": "sparse", "seed": seed, "m": m,
                           "n": V, "k": k, "T": round(T, 6),
                           "total_weight": total,
                           "runtime_ms": round(ms, 5), "repeats": reps,
                           "combinations": r["combinations"],
                           "expected_combinations": math.comb(m, k),
                           "recursive_calls": r["nodes"],
                           "objective": r["objective"],
                           "coverage_pct": round(100 * r["objective"] / total,
                                                 6) if total else "",
                           "selected": " ".join(map(str, r["selected"]))})
    log.close()


# ---------------------------------------------------------------------------
# Common instances for the integrated benchmark
# ---------------------------------------------------------------------------

# (V, density, k, seed). Small ones keep m <= 20 so exhaustive search can
# certify the optimum; the large ones are for runtime/quality only.
EXPORT = [(50, "sparse", 3, 100), (75, "sparse", 3, 101),
          (100, "sparse", 4, 102), (100, "dense", 4, 103),
          (300, "sparse", 5, 104), (400, "dense", 10, 105)]


def export_instances(folder=INSTANCES):
    folder.mkdir(parents=True, exist_ok=True)
    for V, density, k, seed in EXPORT:
        city = gd.make_city(V, density, seed)
        A, T = preprocess(city)
        m = A.shape[0]
        name = f"graph_V{V}_{density}_m{m}_k{k}_s{seed}"
        meta = dict(city["meta"], k=k, T=T, T_percentile=T_PERCENTILE,
                    candidates=[int(c) for c in city["candidates"]],
                    source="study_1_graph_exact/experiments.py --export")
        gd.save_instance(folder / name, A, city["W"], k, meta)
        print(f"wrote {name}.npz  (m={m}, n={V}, k={k}, "
              f"C(m,k)={math.comb(m, k):,})")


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
    import networkx
    env = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "command": " ".join(sys.argv), "quick": args.quick,
           "python": sys.version.split()[0], "numpy": np.__version__,
           "networkx": networkx.__version__,
           "platform": platform.platform(), "processor": platform.processor(),
           "machine": platform.machine(),
           "git_commit": git("rev-parse", "HEAD"),
           "git_dirty": bool(git("status", "--porcelain", "."))}
    (out / "environment.json").write_text(json.dumps(env, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--quick", action="store_true", help="small pilot run")
    p.add_argument("--only", choices=["E1", "E2"], nargs="+")
    p.add_argument("--export", action="store_true",
                   help="only write the common benchmark instances")
    args = p.parse_args(argv)

    if args.export:
        export_instances()
        return

    out = RESULTS / "pilot" if args.quick else RESULTS
    out.mkdir(parents=True, exist_ok=True)
    write_environment(out, args)
    chosen = args.only or ["E1", "E2"]
    t0 = time.perf_counter()
    if "E1" in chosen:
        e1(out, args.quick)
    if "E2" in chosen:
        e2(out, args.quick)
    print(f"done in {time.perf_counter() - t0:.1f} s -> {out}")


if __name__ == "__main__":
    main()
