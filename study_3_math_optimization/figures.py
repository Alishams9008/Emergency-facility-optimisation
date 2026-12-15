"""Figures for Study 3, made from the raw CSVs in results/.

Run from this directory after experiments.py:

    python figures.py

Writes PDF (vector) and 300 dpi PNG files to results/figures/, and prints
the summary numbers used in the captions. No solver is run here: every
point comes from a measured CSV row.

    fig1_lp_gap_status      E2  LP bound above the ILP solution, with status
    fig2_solver_scaling     E3  LP and ILP runtime as the instance grows
    fig3_time_limit         E4  incumbent quality at 1 s vs 5 s time limits
    fig4_formulation        E5  x-only vs x,y-binary ILP formulation

The integrated runtime-vs-quality figure needs the other members' results
and is produced by comparative_evaluation/benchmark.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = RESULTS / "figures"

# Reference palette, light mode. The first three categorical slots are the
# set validated for scatter-type charts (all pairs, colour-vision safe).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2 = "#191919", "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"

FAMILIES = [
    ("random_uniform", 0.05, "Random, sparse (density 0.05)"),
    ("random_uniform", 0.15, "Random, dense (density 0.15)"),
    ("overlapping", None, "Overlapping hotspots"),
]


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "text.color": TEXT, "axes.labelcolor": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.edgecolor": "#b3b3b3", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 6,
    })


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote results/figures/{name}.pdf and .png")


def load(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def family_mask(df, itype, density):
    mask = df.instance_type == itype
    if density is not None:
        mask &= np.isclose(df.density, density)
    return mask


def status_marker(status):
    """Filled = proven optimal, hollow = stopped at the time limit."""
    return "full" if status == "optimal" else "none"


# ---------------------------------------------------------------------------
# Figure 1 (E2): LP bound vs ILP solution, with solver status
# ---------------------------------------------------------------------------

def fig1_lp_gap_status():
    """How far the LP bound sits above the ILP's solution, per instance.

    For a proven optimum (filled) the value is the exact integrality gap.
    For a time-limit run (hollow) the ILP solution may not be optimal, so the
    value only bounds the true gap from above.
    """
    df = load("E2_bound_vs_objective")
    ilp = df[df.algorithm == "ILP"].copy()
    lp = df[df.algorithm == "LP"].set_index("instance_id").upper_bound
    ilp["lp_ub"] = ilp.instance_id.map(lp)
    ilp["gap_pct"] = 100 * (ilp.lp_ub - ilp.objective) / ilp.objective

    ms = sorted(ilp.m.unique())
    ks = sorted(ilp.k.unique())
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    rng = np.random.default_rng(0)  # jitter only, for legibility

    print("Figure 1 (E2): median LP gap on proven optima, proven/total")
    for ax, (itype, dens, title) in zip(axes, FAMILIES):
        sub = ilp[family_mask(ilp, itype, dens)]
        ticks, labels = [], []
        for gi, m in enumerate(ms):
            for ki, k in enumerate(ks):
                x = gi * (len(ks) + 1) + ki
                cell = sub[(sub.m == m) & (sub.k == k)]
                jit = rng.uniform(-0.18, 0.18, len(cell))
                for (_, r), dx in zip(cell.iterrows(), jit):
                    ax.plot(x + dx, r.gap_pct, "o", color=BLUE,
                            fillstyle=status_marker(r.status),
                            markeredgewidth=1.2, ms=5.5)
                opt = cell[cell.status == "optimal"]
                if len(opt):
                    ax.plot([x - 0.3, x + 0.3], [opt.gap_pct.median()] * 2,
                            color=TEXT, lw=1.2)
                n_opt, n = len(opt), len(cell)
                if n_opt < n:
                    ax.annotate(f"{n_opt}/{n}", (x, 0), xytext=(0, -2),
                                textcoords="offset points", ha="center",
                                va="top", fontsize=7, color=TEXT_2)
                ticks.append(x)
                labels.append(f"{k}")
                print(f"  {title[:34]:<34} m={m:<3} k={k:<2} median gap "
                      f"(proven) = {opt.gap_pct.median() if len(opt) else float('nan'):5.2f}%"
                      f"  proven {n_opt}/{n}")
            centre = gi * (len(ks) + 1) + (len(ks) - 1) / 2
            ax.text(centre, -0.12, f"m = {m}",
                    transform=ax.get_xaxis_transform(), ha="center",
                    va="top", fontsize=8, color=TEXT)
        ax.set_xticks(ticks, labels)
        ax.set_title(title, loc="left")
        ax.set_xlim(-0.8, ticks[-1] + 0.8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("LP bound above ILP solution (%)")
    for ax in axes:
        ax.set_ylim(bottom=-1.2)
    fig.supxlabel("budget k (top row), grouped by number of candidate "
                  "facilities m (bottom row)", y=-0.09, fontsize=9)
    handles = [
        Line2D([], [], ls="", marker="o", color=BLUE, ms=6,
               label="ILP proven optimal: exact integrality gap"),
        Line2D([], [], ls="", marker="o", color=BLUE, fillstyle="none",
               markeredgewidth=1.2, ms=6,
               label="ILP stopped at 10 s limit: upper limit on the gap"),
        Line2D([], [], color=TEXT, lw=1.2,
               label="median over proven optima"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.07))
    fig.text(0.99, -0.15, "Grey numbers at the foot of a column: proven optimal / "
             "instances (shown only when some timed out). n = 5 seeds "
             "per column.", ha="right", fontsize=7, color=TEXT_2)
    save(fig, "fig1_lp_gap_status")


# ---------------------------------------------------------------------------
# Figure 2 (E3): solver scaling
# ---------------------------------------------------------------------------

def fig2_solver_scaling():
    df = load("E3_scaling")
    limit_ms = 1000 * df[df.algorithm == "ILP"].time_limit_s.dropna().iloc[0]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    print("Figure 2 (E3): median runtime (ms)")
    for alg, color, name in (("LP", BLUE, "LP relaxation"),
                             ("ILP", ORANGE, "ILP")):
        sub = df[df.algorithm == alg]
        med = sub.groupby("m").runtime_ms.median()
        ax.plot(med.index, med.values, color=color, lw=2, zorder=2)
        for _, r in sub.iterrows():
            ax.plot(r.m, r.runtime_ms, "o", color=color,
                    fillstyle=status_marker(r.status), markeredgewidth=1.2,
                    zorder=3)
        ax.annotate(name, (med.index[-1], med.values[-1]),
                    xytext=(6, 8 if alg == "ILP" else 0),
                    textcoords="offset points", va="center",
                    color=TEXT, fontsize=8)
        print("  " + alg + ": " + ", ".join(
            f"m={m}: {v:.1f}" for m, v in med.items()))
    ax.axhline(limit_ms, color=TEXT_2, lw=1, ls="--", zorder=1)
    ax.annotate(f"ILP time limit ({limit_ms / 1000:g} s)",
                (df.m.min(), limit_ms), xytext=(0, 4),
                textcoords="offset points", fontsize=7, color=TEXT_2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ms = sorted(df.m.unique())
    ax.set_xticks(ms, [str(m) for m in ms])
    ax.minorticks_off()
    ax.set_xlim(ms[0] / 1.2, ms[-1] * 1.6)
    ax.set_xlabel("candidate facilities m (n = 5m centres, k = 10)")
    ax.set_ylabel("solve time (ms, log scale)")
    ax.set_title("Overlapping-hotspot instances, 3 seeds per size", loc="left")
    handles = [
        Line2D([], [], ls="", marker="o", color=TEXT_2, ms=6,
               label="solved (ILP proven optimal)"),
        Line2D([], [], ls="", marker="o", color=TEXT_2, fillstyle="none",
               markeredgewidth=1.2, ms=6, label="ILP stopped at time limit"),
        Line2D([], [], color=TEXT_2, lw=2, label="median"),
    ]
    ax.legend(handles=handles, loc="lower right")
    save(fig, "fig2_solver_scaling")


# ---------------------------------------------------------------------------
# Figure 3 (E4): incumbent quality under short time limits
# ---------------------------------------------------------------------------

def fig3_time_limit():
    """Incumbent as % of the tightest bound known for the instance.

    The denominator is the minimum certified bound over all runs of that
    instance, so the 1 s and 5 s points share one reference value and the
    lines compare incumbents directly.
    """
    df = load("E4_incumbent_vs_bound")
    ilp = df[df.algorithm == "ILP"].copy()
    best_ub = ilp.groupby("instance_id").certified_ub.min()
    ilp["quality"] = 100 * ilp.objective / ilp.instance_id.map(best_ub)
    spread = ilp.groupby(["instance_id", "time_limit_s"]).objective.agg(
        lambda s: s.max() - s.min())
    print(f"Figure 3 (E4): max incumbent spread across repeated runs = "
          f"{spread.max():.0f}")
    agg = ilp.groupby(["instance_id", "m", "k", "seed", "time_limit_s"],
                      as_index=False).quality.mean()

    limits = sorted(agg.time_limit_s.unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    colors = {10: BLUE, 20: ORANGE}
    for ax, m in zip(axes, sorted(agg.m.unique())):
        sub = agg[agg.m == m]
        worse = 0
        for (k, seed), g in sub.groupby(["k", "seed"]):
            g = g.sort_values("time_limit_s")
            ax.plot(range(len(limits)), g.quality.values, "-o",
                    color=colors[k], lw=1.6, ms=5.5)
            worse += int(g.quality.values[-1] < g.quality.values[0])
        ax.set_xticks(range(len(limits)), [f"{t:g} s" for t in limits])
        ax.set_xlim(-0.3, len(limits) - 0.7)
        n_inst = sub.groupby(["k", "seed"]).ngroups
        n = sub.instance_id.iloc[0].split("_n")[1].split("_")[0]
        ax.set_title(f"m = {m}, n = {n}\n"
                     f"{worse} of {n_inst} instances worse with more time",
                     loc="left")
        ax.set_xlabel("ILP time limit")
        print(f"  m={m}: {worse}/{n_inst} instances worse at "
              f"{limits[-1]:g} s than at {limits[0]:g} s; quality range "
              f"{sub.quality.min():.1f}-{sub.quality.max():.1f}%")
    axes[0].set_ylabel("ILP incumbent (% of best certified bound)")
    handles = [Line2D([], [], color=c, marker="o", lw=1.6, ms=5.5,
                      label=f"k = {k}") for k, c in colors.items()]
    axes[0].legend(handles=handles, loc="lower right")
    fig.text(0.99, -0.04, "Overlapping-hotspot instances, 3 seeds per "
             "(m, k); each point is the mean of 3 runs (identical here). "
             "No run proved optimality.", ha="right", fontsize=7,
             color=TEXT_2)
    save(fig, "fig3_time_limit")


# ---------------------------------------------------------------------------
# Figure 4 (E5): ILP formulation
# ---------------------------------------------------------------------------

def fig4_formulation():
    df = load("E5_formulation")
    a = df[df.algorithm == "ILP"].set_index("instance_id")
    b = df[df.algorithm == "ILP_xy_binary"].set_index("instance_id")
    j = a[["instance_type", "status", "objective", "runtime_ms",
           "certified_ub"]].join(b[["status", "objective", "runtime_ms"]],
                                 rsuffix="_xy")
    solved = j[(j.status == "optimal") & (j.status_xy == "optimal")]
    timed = j[(j.status != "optimal") | (j.status_xy != "optimal")].copy()
    timed["q_x"] = 100 * timed.objective / timed.certified_ub
    timed["q_xy"] = 100 * timed.objective_xy / timed.certified_ub

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.8))
    fam = {"random_uniform": (BLUE, "dense random (d = 0.15)"),
           "overlapping": (ORANGE, "overlapping hotspots")}

    # Panel A: runtime on instances both formulations proved optimal.
    for itype, (color, _) in fam.items():
        s = solved[solved.instance_type == itype]
        ax1.plot(s.runtime_ms / 1000, s.runtime_ms_xy / 1000, "o",
                 color=color, ms=6)
    lo = 0.8 * min(solved.runtime_ms.min(), solved.runtime_ms_xy.min()) / 1000
    hi = 1.25 * max(solved.runtime_ms.max(), solved.runtime_ms_xy.max()) / 1000
    ax1.plot([lo, hi], [lo, hi], color=TEXT_2, lw=1, ls="--")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_aspect("equal")
    tick_vals = [t for t in (0.25, 0.5, 1, 2, 4, 8) if lo <= t <= hi]
    ax1.set_xticks(tick_vals, [f"{t:g}" for t in tick_vals])
    ax1.set_yticks(tick_vals, [f"{t:g}" for t in tick_vals])
    ax1.minorticks_off()
    ax1.set_xlabel("x integer only: solve time (s)")
    ax1.set_ylabel("x and y integer: solve time (s)")
    ratio = (solved.runtime_ms_xy / solved.runtime_ms).median()
    ax1.set_title(f"A. Both proven optimal ({len(solved)} instances)",
                  loc="left")
    ax1.text(0.04, 0.96, f"above the line: x-only is faster\n"
             f"median slowdown of x,y model: {ratio:.2f}x",
             transform=ax1.transAxes, va="top", fontsize=7, color=TEXT_2)

    # Panel B: incumbent quality where at least one hit the time limit.
    for itype, (color, _) in fam.items():
        s = timed[timed.instance_type == itype]
        ax2.plot(s.q_x, s.q_xy, "o", color=color, ms=6)
    lo2 = min(timed.q_x.min(), timed.q_xy.min()) - 3
    ax2.plot([lo2, 100], [lo2, 100], color=TEXT_2, lw=1, ls="--")
    ax2.set_xlim(lo2, 100.5)
    ax2.set_ylim(lo2, 100.5)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x integer only: incumbent (% of bound)")
    ax2.set_ylabel("x and y integer: incumbent (% of bound)")
    better = int((timed.objective > timed.objective_xy).sum())
    equal = int((timed.objective == timed.objective_xy).sum())
    ax2.set_title(f"B. Stopped at 10 s limit ({len(timed)} instances)",
                  loc="left")
    ax2.text(0.04, 0.96, f"below the line: x-only found a better solution\n"
             f"x-only better on {better}, equal on {equal}, "
             f"worse on {len(timed) - better - equal}",
             transform=ax2.transAxes, va="top", fontsize=7, color=TEXT_2)

    handles = [Line2D([], [], ls="", marker="o", color=c, ms=6, label=l)
               for c, l in fam.values()]
    handles.append(Line2D([], [], color=TEXT_2, lw=1, ls="--",
                          label="equal performance"))
    fig.tight_layout()
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.98))
    print(f"Figure 4 (E5): {len(solved)} both optimal, same objective: "
          f"{bool((solved.objective == solved.objective_xy).all())}, "
          f"median x,y/x runtime = {ratio:.2f}; timeouts: x-only better "
          f"{better}, equal {equal}, worse {len(timed) - better - equal}")
    save(fig, "fig4_formulation")


def main():
    style()
    fig1_lp_gap_status()
    fig2_solver_scaling()
    fig3_time_limit()
    fig4_formulation()


if __name__ == "__main__":
    main()
