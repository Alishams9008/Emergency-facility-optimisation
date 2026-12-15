"""Integrated cross-track benchmark (project plan, section 14).

Runs every available method on the same coverage instances, on one machine,
and writes one CSV row per (instance, method).

    python benchmark.py                 # real run on instances/*.npz
    python benchmark.py --demo          # development run (see below)
    python benchmark.py --figure-only   # redraw the figure from the CSV

Instances
    instances/<name>.npz with keys A (bool, m x n), W (int, n), k (int),
    exported by Member 1 from graph-derived coverage. An optional sidecar
    instances/<name>.json holds metadata (seed, graph parameters, ...).

Methods (REGISTRY below)
    Each member exposes plain functions ``f(A, W, k) -> dict`` in their
    study folder's algorithms.py. The dict must contain:
        "selected"  list/array of chosen facility indices (feasible methods)
    and may contain:
        "objective", "status", "upper_bound", "marginal_evaluations".
    A method whose file or function does not exist yet is skipped with a
    notice. Change REGISTRY if a member uses other function names.

Fairness rules applied here
    * The benchmark times every call itself (time.perf_counter around the
      call), so all methods are timed the same way. Calls under 100 ms are
      repeated up to 5 times and the median is kept.
    * Every feasible answer is re-scored with one shared evaluator and
      checked for budget, duplicates and valid indices. A self-reported
      objective that disagrees is flagged, never trusted.
    * Reference value per instance: a proven optimum (exhaustive search, or
      ILP with status "optimal") if one exists; otherwise the tightest
      certified upper bound min(LP bound, ILP bound), in which case the
      reported ratio is only a lower bound on the true approximation ratio.

Demo mode
    ``--demo`` runs on small generated instances and adds two placeholder
    methods (dummy_random, dummy_top_k) so the pipeline can be developed
    before the other tracks exist. Output goes to results/demo/, which is
    not committed. Demo numbers must never appear in the report.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INSTANCES = HERE / "instances"
RESULTS = HERE / "results"

FAST_MS = 100.0
MAX_REPEATS = 5
EXHAUSTIVE_CAP = 2_000_000  # skip exhaustive search above C(m, k) = this

COLUMNS = [
    "instance_id", "seed", "m", "n", "k", "total_weight", "algorithm",
    "kind", "runtime_ms", "repeats", "objective", "reported_objective",
    "status", "upper_bound", "marginal_evaluations", "n_selected",
    "reference_type", "reference_value", "ratio", "ratio_is_lower_bound",
    "coverage_pct", "validation",
]


# ---------------------------------------------------------------------------
# Method registry
# ---------------------------------------------------------------------------

@dataclass
class Method:
    name: str
    study: str | None        # study folder, None for built-in placeholders
    function: str | object   # function name, or a callable for built-ins
    kind: str                # "exact", "feasible" or "bound"
    kwargs: dict = field(default_factory=dict)
    dummy: bool = False


REGISTRY = [
    Method("Exhaustive", "study_1_graph_exact", "solve_exhaustive", "exact"),
    Method("Greedy", "study_2_greedy_hybrid", "solve_greedy", "feasible"),
    Method("LazyGreedy", "study_2_greedy_hybrid", "solve_lazy_greedy",
           "feasible"),
    Method("LG-LS", "study_2_greedy_hybrid", "solve_lg_ls", "feasible"),
    Method("ILP", "study_3_math_optimization", "solve", "feasible"),
    Method("LP", "study_3_math_optimization", "solve_bound", "bound"),
]


def dummy_random(A, W, k, seed=0):
    """Placeholder: k facilities chosen uniformly at random."""
    rng = np.random.default_rng(seed)
    m = A.shape[0]
    return {"selected": rng.choice(m, size=min(k, m), replace=False)}


def dummy_top_k(A, W, k):
    """Placeholder: the k facilities with the largest individual coverage."""
    single = (A.astype(np.int64) @ np.asarray(W, dtype=np.int64))
    order = np.lexsort((np.arange(A.shape[0]), -single))  # ties: lower index
    return {"selected": order[:k]}


DUMMIES = [
    Method("dummy_random", None, dummy_random, "feasible", dummy=True),
    Method("dummy_top_k", None, dummy_top_k, "feasible", dummy=True),
]


# ---------------------------------------------------------------------------
# Loading member code without module-name clashes
# ---------------------------------------------------------------------------

def load_study_module(study: str, filename: str = "algorithms.py"):
    """Import <study>/<filename> under a unique module name.

    Every study folder has its own algorithms.py and generate_data.py, so a
    plain import would return whichever was loaded first. The study folder
    is put first on sys.path while its module executes, and any cached
    modules with the same names as its files are set aside and restored.
    Returns None if the study or the file does not exist.
    """
    folder = ROOT / study
    path = folder / filename
    if not path.exists():
        return None
    local_names = {p.stem for p in folder.glob("*.py")}
    saved = {name: sys.modules.pop(name) for name in list(sys.modules)
             if name in local_names}
    sys.path.insert(0, str(folder))
    try:
        unique = f"benchmark_{study}_{Path(filename).stem}"
        spec = importlib.util.spec_from_file_location(unique, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[unique] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(folder))
        for name in local_names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def resolve_methods(methods, ilp_time_limit):
    """Return [(Method, callable)] for available methods; report the rest."""
    available, modules = [], {}
    for meth in methods:
        if callable(meth.function):
            available.append((meth, meth.function))
            continue
        if meth.study not in modules:
            try:
                modules[meth.study] = load_study_module(meth.study)
            except Exception as exc:  # broken member code: report and skip
                print(f"  ! could not import {meth.study}/algorithms.py: "
                      f"{exc!r}")
                modules[meth.study] = None
        module = modules[meth.study]
        func = getattr(module, meth.function, None) if module else None
        if func is None:
            where = f"{meth.study}/algorithms.py:{meth.function}"
            print(f"  - {meth.name:<12} not available ({where} missing), "
                  f"skipped")
            continue
        if meth.name == "ILP":
            meth.kwargs.setdefault("time_limit", ilp_time_limit)
        available.append((meth, func))
        print(f"  + {meth.name:<12} from {meth.study}")
    return available


# ---------------------------------------------------------------------------
# Instances
# ---------------------------------------------------------------------------

def validate_instance(A, W, k):
    if A.ndim != 2:
        raise ValueError(f"A must be 2-D, got shape {A.shape}")
    if W.shape != (A.shape[1],):
        raise ValueError(f"W must have shape ({A.shape[1]},), got {W.shape}")
    if np.any(W < 0):
        raise ValueError("weights must be nonnegative")
    if not 0 <= k <= A.shape[0]:
        raise ValueError(f"k={k} outside 0..{A.shape[0]}")


def load_instances(folder: Path):
    """Yield (instance_id, A, W, k, meta) for every .npz in ``folder``."""
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as data:
            A = data["A"].astype(bool)
            W = data["W"].astype(np.int64)
            k = int(data["k"])
        validate_instance(A, W, k)
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        yield path.stem, A, W, k, meta


def demo_instances():
    """Small generated instances for --demo, from Study 3's generator."""
    gd = load_study_module("study_3_math_optimization", "generate_data.py")
    random_uniform, overlapping = gd.random_uniform, gd.overlapping
    for seed in range(3):
        A, W, k, _ = random_uniform(15, 80, 3, density=0.15, seed=seed)
        yield f"demo_random_m15_k3_s{seed}", A, W, k, {"seed": seed}
        A, W, k, _ = overlapping(40, 200, 5, seed=seed)
        yield f"demo_overlap_m40_k5_s{seed}", A, W, k, {"seed": seed}


# ---------------------------------------------------------------------------
# Running and checking one method
# ---------------------------------------------------------------------------

def evaluate(A, W, selected) -> int:
    """Shared objective: weight of centres covered at least once."""
    if len(selected) == 0:
        return 0
    return int(W[A[np.asarray(selected, dtype=np.int64)].any(axis=0)].sum())


def run_timed(func, A, W, k, kwargs):
    """Time the call externally; repeat fast calls and keep the median."""
    times, result = [], None
    for _ in range(MAX_REPEATS):
        t0 = time.perf_counter()
        result = func(A.copy(), W.copy(), k, **kwargs)
        times.append((time.perf_counter() - t0) * 1000.0)
        if times[0] >= FAST_MS:
            break
    return result, statistics.median(times), len(times)


def check_feasible(A, W, k, result):
    """Validate a feasible answer. Returns (objective, n_selected, flags)."""
    flags = []
    selected = result.get("selected")
    if selected is None:
        return None, None, flags  # e.g. ILP timed out with no incumbent
    sel = np.asarray(selected).ravel()
    if sel.size and not np.issubdtype(sel.dtype, np.integer):
        if np.all(np.equal(np.mod(sel, 1), 0)):
            sel = sel.astype(np.int64)
        else:
            return None, None, ["non_integer_indices"]
    sel = sel.astype(np.int64)
    if sel.size and (sel.min() < 0 or sel.max() >= A.shape[0]):
        return None, int(sel.size), ["index_out_of_range"]
    if np.unique(sel).size != sel.size:
        flags.append("duplicate_facilities")
        sel = np.unique(sel)
    if sel.size > k:
        flags.append("over_budget")
    objective = evaluate(A, W, sel)
    reported = result.get("objective")
    if reported is not None and abs(float(reported) - objective) > 1e-6:
        flags.append("objective_mismatch")
    return objective, int(sel.size), flags


def run_method(meth, func, A, W, k):
    """Run one method on one instance. Never raises."""
    row = {"algorithm": meth.name, "kind": meth.kind}
    if meth.kind == "exact":
        combos = math.comb(A.shape[0], min(k, A.shape[0]))
        if combos > EXHAUSTIVE_CAP:
            row.update(status="skipped_too_large", runtime_ms=None,
                       validation=f"C(m,k)={combos} > cap {EXHAUSTIVE_CAP}")
            return row
    try:
        result, ms, reps = run_timed(func, A, W, k, meth.kwargs)
    except Exception as exc:
        traceback.print_exc()
        row.update(status="error", runtime_ms=None,
                   validation=f"exception: {exc!r}"[:200])
        return row
    if not isinstance(result, dict):
        row.update(status="error", runtime_ms=ms,
                   validation="method did not return a dict")
        return row

    row.update(runtime_ms=ms, repeats=reps,
               status=result.get("status") or
               ("optimal" if meth.kind == "exact" else "ok"),
               upper_bound=result.get("upper_bound"),
               marginal_evaluations=result.get("marginal_evaluations"),
               reported_objective=result.get("objective"))
    flags = []
    if meth.kind in ("exact", "feasible"):
        objective, n_sel, flags = check_feasible(A, W, k, result)
        row.update(objective=objective, n_selected=n_sel)
    row["_flags"] = flags
    return row


# ---------------------------------------------------------------------------
# Reference value and derived metrics per instance
# ---------------------------------------------------------------------------

def valid(row):
    return row.get("objective") is not None and not row["_flags"]


def add_reference(rows, W):
    """Fill reference_type/value, ratio and cross-method consistency flags."""
    proven = [r["objective"] for r in rows if valid(r) and (
        r["kind"] == "exact" or
        (r["algorithm"] == "ILP" and r["status"] == "optimal"))]
    bounds = [float(r["upper_bound"]) for r in rows
              if r.get("upper_bound") is not None
              and r["status"] not in ("error",)
              and r["algorithm"] in ("LP", "ILP")]

    if proven:
        ref, ref_type = max(proven), "proven_optimum"
        if len(set(proven)) > 1:
            for r in rows:
                r["_flags"].append("proven_optima_disagree")
    elif bounds:
        ref, ref_type = min(bounds), "certified_upper_bound"
    else:
        ref, ref_type = None, "none"

    total = int(np.sum(W))
    for r in rows:
        r["reference_type"] = ref_type
        r["reference_value"] = ref
        obj = r.get("objective")
        if obj is not None and ref is not None:
            if obj > ref + 1e-6 * max(1.0, ref):
                r["_flags"].append("exceeds_reference")
            r["ratio"] = obj / ref if ref > 0 else None  # N/A when ref = 0
            r["ratio_is_lower_bound"] = ref_type == "certified_upper_bound"
        if obj is not None:
            r["coverage_pct"] = 100.0 * obj / total if total > 0 else None
        if (r["kind"] == "bound" and r.get("upper_bound") is not None
                and proven and float(r["upper_bound"]) < max(proven) - 1e-6):
            r["_flags"].append("bound_below_optimum")
        r["validation"] = r.get("validation") or (
            ";".join(r["_flags"]) if r["_flags"] else "ok")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def benchmark(instances, methods, out_csv):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    problems = 0
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for inst_id, A, W, k, meta in instances:
            m, n = A.shape
            rows = [run_method(meth, func, A, W, k) for meth, func in methods]
            add_reference(rows, W)
            for r in rows:
                r.update(instance_id=inst_id, seed=meta.get("seed"), m=m,
                         n=n, k=k, total_weight=int(W.sum()))
                writer.writerow({c: ("" if r.get(c) is None else r.get(c))
                                 for c in COLUMNS})
                if r["validation"] != "ok" and r["status"] != \
                        "skipped_too_large":
                    problems += 1
                    print(f"  ! {inst_id} {r['algorithm']}: "
                          f"{r['validation']}")
            f.flush()
            summary = "  ".join(
                "{}={}".format(r["algorithm"], "-" if r.get("ratio") is None
                               else "{:.3f}".format(r["ratio"]))
                for r in rows if r["kind"] != "bound")
            print(f"[{inst_id}] m={m} n={n} k={k} ref="
                  f"{rows[0]['reference_type']}: {summary}", flush=True)
    print(f"\nwrote {out_csv} ({problems} flagged rows)")
    return problems


def write_environment(path, args, methods):
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE,
                                capture_output=True, text=True,
                                timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "numpy": np.__version__,
        "scipy": scipy.__version__, "platform": platform.platform(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "git_commit": commit, "arguments": vars(args),
        "methods": [m.name for m, _ in methods],
        "timing": f"external perf_counter, median of up to {MAX_REPEATS} "
                  f"repeats for calls under {FAST_MS:g} ms",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(env, indent=2, default=str))


# ---------------------------------------------------------------------------
# Integrated figure: runtime vs solution quality
# ---------------------------------------------------------------------------

def make_figure(csv_path, out_stem, demo=False):
    """Runtime (log) vs quality for every feasible method.

    Quality is objective / reference. Hollow markers mean the reference is
    only a certified upper bound, so the plotted value is a lower bound on
    the true ratio. The LP is not plotted: it is a bound, not a placement.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(csv_path)
    df = df[(df.kind != "bound") & df.ratio.notna() & df.runtime_ms.notna()
            & (df.validation == "ok")]
    if df.empty:
        print("no plottable rows; figure skipped")
        return
    # Reference palette slots in fixed order; marker shape and direct labels
    # carry identity as well, so colour is never the only cue.
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
               "#008a17", "#6a4ce2", "#ec4647"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    order = [m.name for m in REGISTRY + DUMMIES]
    names = [n for n in order if n in set(df.algorithm)]

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "axes.axisbelow": True})
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, name in enumerate(names):
        sub = df[df.algorithm == name]
        color, marker = palette[i % 8], markers[i % 8]
        for lower, fill in ((False, "full"), (True, "none")):
            s = sub[sub.ratio_is_lower_bound == lower]
            ax.plot(s.runtime_ms, 100 * s.ratio, marker, color=color,
                    fillstyle=fill, ms=5, alpha=0.55, markeredgewidth=1)
        x, y = sub.runtime_ms.median(), 100 * sub.ratio.median()
        ax.plot(x, y, marker, color=color, ms=10, markeredgecolor="#191919",
                markeredgewidth=1.2, zorder=4)
        ax.annotate(name, (x, y), xytext=(7, 6), textcoords="offset points",
                    fontsize=8, color="#191919", zorder=5)
    ax.set_xscale("log")
    ax.set_xlabel("runtime (ms, log scale, measured by the benchmark)")
    ax.set_ylabel("objective (% of reference)")
    n_inst = df.instance_id.nunique()
    title = (f"Runtime vs solution quality on {n_inst} common instances")
    if demo:
        title = "DEMO with placeholder methods - not results\n" + title
    ax.set_title(title, loc="left")
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], ls="", marker="o", color="#666666",
               label="vs proven optimum"),
        Line2D([], [], ls="", marker="o", color="#666666", fillstyle="none",
               label="vs certified bound (lower bound on ratio)"),
        Line2D([], [], ls="", marker="o", color="#666666", ms=10,
               markeredgecolor="#191919", label="median per method"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8)
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_stem}.pdf and .png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv=None):
    global EXHAUSTIVE_CAP
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demo", action="store_true",
                        help="generated instances + placeholder methods, "
                             "output to results/demo/")
    parser.add_argument("--instances", type=Path, default=INSTANCES)
    parser.add_argument("--ilp-time-limit", type=float, default=10.0)
    parser.add_argument("--exhaustive-cap", type=int, default=EXHAUSTIVE_CAP,
                        help="skip exhaustive search above C(m, k) = this")
    parser.add_argument("--figure-only", action="store_true")
    args = parser.parse_args(argv)
    EXHAUSTIVE_CAP = args.exhaustive_cap

    out_dir = RESULTS / "demo" if args.demo else RESULTS
    out_csv = out_dir / "benchmark.csv"
    fig_stem = out_dir / "fig_runtime_vs_quality"
    if args.figure_only:
        make_figure(out_csv, fig_stem, demo=args.demo)
        return 0

    print("Methods:")
    methods = resolve_methods(REGISTRY + (DUMMIES if args.demo else []),
                              args.ilp_time_limit)
    if args.demo:
        instances = list(demo_instances())
    else:
        instances = list(load_instances(args.instances))
        if not instances:
            print(f"No .npz instances in {args.instances}. Member 1 exports "
                  f"them there; use --demo to test the pipeline.")
            return 1
    print(f"\n{len(instances)} instances, {len(methods)} methods\n")
    write_environment(out_dir / "environment.json", args, methods)
    problems = benchmark(instances, methods, out_csv)
    make_figure(out_csv, fig_stem, demo=args.demo)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
