"""Figures for Study 2, made from the raw CSVs in results/.

Run from this directory after experiments.py:

    python figures.py

Writes PDF (vector) and 300 dpi PNG files to results/figures/ and prints the
summary numbers used in the captions. No algorithm is run here: every point
comes from a measured CSV row.

    fig1_approximation_quality   E1  ratio to the brute-force optimum
    fig2_lazy_and_local_search   E2  marginal-gain evaluations, Greedy vs Lazy
                                 E3  objective after each accepted swap
    fig3_improvement_heatmap     E3  (optional) where local search helps

The palette and style match Study 3's figures so the report is consistent.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = RESULTS / "figures"

# Same validated reference palette as Study 3 (light mode).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2 = "#191919", "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"

TYPES_E1 = [("random_uniform", "Random coverage (density 0.1)"),
            ("overlapping", "Overlapping clusters")]
TYPES_E3 = [("random_uniform", "Random coverage (density 0.05)"),
            ("overlapping", "Overlapping clusters")]
TYPE_LABEL = {"random_uniform": "Random", "overlapping": "Overlapping"}
TYPE_COLOR = {"random_uniform": BLUE, "overlapping": ORANGE}
GREEDY_BOUND = 100 * (1 - 1 / np.e)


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


# ---------------------------------------------------------------------------
# Figure 1 (E1): approximation ratio against the exact optimum
# ---------------------------------------------------------------------------

def fig1_approximation_quality():
    df = load("E1_quality")
    df = df[df.instance_type.isin([t for t, _ in TYPES_E1])].copy()
    df["ratio_pct"] = 100 * df.ratio

    # Greedy and Lazy Greedy select identical sets (checked here), so they
    # share one box.
    g = df[df.algorithm == "Greedy"].set_index("instance_id")
    lz = df[df.algorithm == "LazyGreedy"].set_index("instance_id")
    assert (g.objective == lz.objective).all()
    assert lz.same_selection_as_greedy.astype(str).eq("True").all()

    methods = [("Greedy", "Greedy = Lazy Greedy", BLUE),
               ("LG-LS", "LG-LS (Lazy Greedy + local search)", ORANGE)]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    ms = sorted(df.m.unique())
    lo = df.ratio_pct.min()
    print("Figure 1 (E1):")
    for ax, (itype, title) in zip(axes, TYPES_E1):
        sub = df[df.instance_type == itype]
        for gi, m in enumerate(ms):
            for mi, (alg, _, color) in enumerate(methods):
                vals = sub[(sub.m == m) & (sub.algorithm == alg)].ratio_pct
                x = gi + (mi - 0.5) * 0.36
                ax.boxplot(vals, positions=[x], widths=0.28,
                           showfliers=False, patch_artist=True,
                           medianprops=dict(color=TEXT, lw=1.4),
                           boxprops=dict(facecolor=color, alpha=0.25,
                                         edgecolor=color, lw=1),
                           whiskerprops=dict(color=color, lw=1),
                           capprops=dict(color=color, lw=1))
                jitter = rng.uniform(-0.09, 0.09, vals.size)
                ax.plot(x + jitter, vals, "o", ms=3, color=color, alpha=0.55,
                        mec="none", zorder=3)
                share = 100 * (vals >= 100 - 1e-9).mean()
                ax.text(x, lo - 0.9, f"{share:.0f}%", ha="center",
                        va="top", fontsize=7, color=TEXT_2)
                print(f"  {itype:15s} m={m:2d} {alg:7s} n={vals.size} "
                      f"median={vals.median():.2f}% min={vals.min():.2f}% "
                      f"optimal={share:.0f}%")
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([f"m = {m}" for m in ms])
        ax.set_title(title)
        ax.set_xlim(-0.6, len(ms) - 0.4)
    axes[0].set_ylabel("Objective as % of the exact optimum")
    axes[0].set_ylim(lo - 2.6, 100.8)
    handles = [Patch(facecolor=c, alpha=0.4, edgecolor=c, label=l)
               for _, l, c in methods]
    fig.legend(handles=handles, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.04))
    n_inst = df.instance_id.nunique()
    fig.text(0.01, -0.01,
             f"{n_inst} instances (n = 100, k in {{3, 4, 5}}, 20 seeds per "
             f"m and type). Numbers under each box: share of instances "
             f"solved optimally.\nThe worst-case guarantee "
             f"({GREEDY_BOUND:.1f}% of optimum) lies far below the axis.",
             ha="left", va="top", fontsize=7, color=TEXT_2)
    fig.tight_layout()
    save(fig, "fig1_approximation_quality")

    for alg in ("Greedy", "LG-LS"):
        s = df[df.algorithm == alg]
        print(f"  all {alg}: optimal {100 * (s.ratio >= 1 - 1e-12).mean():.1f}%"
              f", min {s.ratio_pct.min():.2f}%, mean {s.ratio_pct.mean():.2f}%")
    h = df[df.algorithm == "LG-LS"]
    print(f"  LG-LS improved on {(h.improvement > 0).sum()} of {len(h)}; "
          f"still below optimum on {(h.ratio < 1).sum()}")


# ---------------------------------------------------------------------------
# Figure 2 (E2 + E3): what lazy evaluation and local search contribute
# ---------------------------------------------------------------------------

def fig2_lazy_and_local_search():
    e2 = load("E2_lazy")
    e3 = load("E3_local_search")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.4))
    print("Figure 2 (E2, E3):")

    # (a) evaluations vs m, k = 10, every instance shown
    ms = sorted(e2.m.unique())
    k_show = e2.k.max()
    rng = np.random.default_rng(1)
    for alg, color, label in (("Greedy", BLUE, "Conventional Greedy"),
                              ("LazyGreedy", ORANGE, "Lazy Greedy")):
        s = e2[(e2.algorithm == alg) & (e2.k == k_show)]
        med = s.groupby("m").marginal_evaluations.median()
        ax1.plot(med.index, med.values, color=color, lw=2, marker="o",
                 ms=6, label=label, zorder=3)
        ax1.plot(s.m * np.exp(rng.uniform(-0.05, 0.05, len(s))),
                 s.marginal_evaluations, "o", ms=3, color=color, alpha=0.4,
                 mec="none", zorder=2)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks(ms)
    ax1.set_xticklabels([str(m) for m in ms])
    ax1.minorticks_off()
    ax1.set_xlabel("Candidate facilities m (log scale)")
    ax1.set_ylabel("Marginal-gain evaluations (log scale)")
    ax1.set_title(f"(a) Evaluations to select k = {k_show}")
    ax1.legend(loc="upper left")

    piv = e2[e2.algorithm.isin(["Greedy", "LazyGreedy"])].pivot_table(
        index="instance_id", columns="algorithm",
        values=["marginal_evaluations", "runtime_ms"])
    piv["k"] = e2.groupby("instance_id").k.first()
    piv["m"] = e2.groupby("instance_id").m.first()
    saved = 1 - piv.marginal_evaluations.LazyGreedy / \
        piv.marginal_evaluations.Greedy
    speed = piv.runtime_ms.Greedy / piv.runtime_ms.LazyGreedy
    for (m, k), grp in saved.groupby([piv.m, piv.k]):
        print(f"  m={m:3d} k={k:2d}: lazy saves median "
              f"{100 * grp.median():.0f}% of evaluations "
              f"(range {100 * grp.min():.0f}-{100 * grp.max():.0f}%), "
              f"median speedup {speed[grp.index].median():.2f}x")
    same = e2[e2.algorithm == "LazyGreedy"].same_selection_as_greedy
    print(f"  identical selections: {same.astype(str).eq('True').sum()} "
          f"of {len(same)}")
    sk = saved[piv.k == k_show]
    for m in ms:
        v = sk[piv.m[sk.index] == m].median()
        y = piv.marginal_evaluations.LazyGreedy[
            (piv.k == k_show) & (piv.m == m)].median()
        ax1.annotate(f"-{100 * v:.0f}%", (m, y), xytext=(9, 0),
                     textcoords="offset points", ha="left", va="center",
                     fontsize=7,
                     color=TEXT_2)

    # (b) objective gain after each accepted swap
    h = e3[e3.algorithm == "LG-LS"].copy()
    improved = h[h.improvement > 0]
    for _, r in improved.iterrows():
        trace = np.array([float(x) for x in str(r.trace).split()])
        gain_pp = 100 * (trace - trace[0]) / r.total_weight
        ax2.plot(range(len(trace)), gain_pp, "-o", lw=1, ms=3.5,
                 color=TYPE_COLOR[r.instance_type], alpha=0.6)
    ax2.set_xlabel("Accepted swaps")
    ax2.set_ylabel("Coverage gain over Lazy Greedy\n(percentage points)")
    ax2.set_title("(b) Local-search improvement per swap")
    ax2.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax2.set_xlim(left=-0.2)
    ax2.set_ylim(bottom=-0.2)
    lines = []
    for itype in ("random_uniform", "overlapping"):
        n_all = (h.instance_type == itype).sum()
        n_imp = (improved.instance_type == itype).sum()
        lines.append(Line2D([], [], color=TYPE_COLOR[itype], marker="o",
                            lw=1, ms=3.5, label=f"{TYPE_LABEL[itype]}: "
                            f"{n_imp} of {n_all} improved"))
        sub = h[h.instance_type == itype]
        imp_sub = sub[sub.improvement > 0]
        print(f"  {itype}: improved {n_imp}/{n_all}; gain among improved "
              f"median {imp_sub.improvement_pp.median():.2f} pp, max "
              f"{imp_sub.improvement_pp.max():.2f} pp; swaps max "
              f"{sub.swaps_accepted.max()}; cap hit {sub.hit_swap_cap.sum()}")
    ax2.legend(handles=lines, loc="upper right")
    fig.text(0.01, -0.01,
             "E2/E3: m in {20, 50, 100}, n in {100, 500}, k in {3, 5, 10}, "
             "random (density 0.05) and overlapping, 5 seeds; 180 instances."
             "\nPanel (a): k = 10, small dots are single instances, labels "
             "give the median saving. Panel (b): only instances with at "
             "least one improving swap.", ha="left", va="top", fontsize=7,
             color=TEXT_2)
    fig.tight_layout()
    save(fig, "fig2_lazy_and_local_search")

    # runtime cost of local search (RQ5)
    t = e3.pivot_table(index="instance_id", columns="algorithm",
                       values="runtime_ms")
    ratio = t["LG-LS"] / t["LazyGreedy"]
    print(f"  LG-LS runtime / Lazy Greedy runtime: median {ratio.median():.2f}x"
          f" (range {ratio.min():.2f}-{ratio.max():.2f}x); LG-LS median "
          f"{t['LG-LS'].median():.2f} ms, max {t['LG-LS'].max():.2f} ms")
    l100 = e3[e3.algorithm == "LG-LS_L100"].set_index("instance_id")
    l10 = h.set_index("instance_id")
    print(f"  raising the swap cap 10 -> 100 changed "
          f"{(l100.objective != l10.objective).sum()} objectives")


# ---------------------------------------------------------------------------
# Figure 3 (E3, optional): where local search helps
# ---------------------------------------------------------------------------

def fig3_improvement_heatmap():
    e3 = load("E3_local_search")
    h = e3[e3.algorithm == "LG-LS"]
    ms, ks = sorted(h.m.unique()), sorted(h.k.unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    vmax = h.groupby(["instance_type", "m", "k"]).improvement_pp.mean().max()
    for ax, (itype, title) in zip(axes, TYPES_E3):
        sub = h[h.instance_type == itype]
        mean = sub.pivot_table(index="k", columns="m",
                               values="improvement_pp", aggfunc="mean")
        share = sub.assign(imp=sub.improvement > 0).pivot_table(
            index="k", columns="m", values="imp", aggfunc="sum")
        count = sub.pivot_table(index="k", columns="m",
                                values="improvement", aggfunc="size")
        im = ax.imshow(mean.loc[ks, ms].values, cmap="Blues", vmin=0,
                       vmax=vmax, origin="lower", aspect="auto")
        for yi, k in enumerate(ks):
            for xi, m in enumerate(ms):
                v = mean.loc[k, m]
                ax.text(xi, yi, f"{v:.2f} pp\n{share.loc[k, m]:.0f}/"
                        f"{count.loc[k, m]:.0f}", ha="center", va="center",
                        fontsize=7.5,
                        color=SURFACE if v > 0.6 * vmax else TEXT)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([str(m) for m in ms])
        ax.set_yticks(range(len(ks)))
        ax.set_yticklabels([str(k) for k in ks])
        ax.set_xlabel("Candidate facilities m")
        ax.set_title(title)
        ax.grid(False)
    axes[0].set_ylabel("Budget k")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
    cb.set_label("Mean coverage gain (pp)")
    cb.outline.set_visible(False)
    fig.text(0.01, -0.02,
             "Each cell: mean gain of LG-LS over Lazy Greedy (percentage "
             "points of total population) and the number of instances that "
             "improved,\nout of 10 (n in {100, 500} x 5 seeds). E3 "
             "instances, swap cap 10.", ha="left", va="top", fontsize=7,
             color=TEXT_2)
    save(fig, "fig3_improvement_heatmap")


def main():
    style()
    fig1_approximation_quality()
    fig2_lazy_and_local_search()
    fig3_improvement_heatmap()


if __name__ == "__main__":
    main()
