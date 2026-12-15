"""Figures for Study 1, drawn from the raw CSVs in results/.

    fig1_network          Weighted network: node size = population, node
                          colour = travel time to the nearest selected
                          facility, the exhaustive-search optimum marked.
    fig2_exhaustive       Exhaustive-search runtime (log scale) and number of
                          combinations C(m, k) against the candidate count.
    fig3_preprocessing    (optional) Dijkstra + coverage-matrix time against
                          graph size, for the two road densities.

Run from this directory after experiments.py:

    python figures.py > results/figures/caption_numbers.txt

Each figure is saved as PDF and 300 dpi PNG in results/figures/. The numbers
printed are the ones to quote in the captions and the report.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import generate_data as gd
from algorithms import (candidate_distances, coverage_matrix,
                        exhaustive_search, threshold_from_percentile)
from experiments import T_PERCENTILE

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGS = RESULTS / "figures"

# Colours (light background). Categorical slots in a fixed order:
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# One-hue sequential ramp, light (short time) -> dark (long time).
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.facecolor": "white",
    "savefig.facecolor": "white", "legend.frameon": False,
})


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote results/figures/{name}.pdf and .png")


# ---------------------------------------------------------------------------
# Figure 1: the network
# ---------------------------------------------------------------------------

def fig1_network(V=100, density="sparse", seed=0, k=4):
    city = gd.make_city(V, density, seed)
    D = candidate_distances(city["adj"], city["candidates"])
    T = threshold_from_percentile(D, T_PERCENTILE)
    A, W = coverage_matrix(D, T), city["W"]
    best = exhaustive_search(A, W, k)
    chosen = city["candidates"][best["selected"]]

    # Travel time from every node to its nearest SELECTED facility.
    nearest = D[best["selected"]].min(axis=0)
    covered = nearest <= T

    G, pos = city["G"], city["pos"]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.grid(False)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#c8c8c8", width=0.7)
    sizes = 8 + 70 * (W - W.min()) / max(W.max() - W.min(), 1)
    nodes = ax.scatter(*np.array([pos[v] for v in range(V)]).T, s=sizes,
                       c=nearest, cmap=SEQ, vmin=0, vmax=nearest.max(),
                       edgecolors=np.where(covered, TEXT, "white"),
                       linewidths=np.where(covered, 0.8, 0.4), zorder=3)
    others = [c for c in city["candidates"] if c not in set(chosen)]
    ax.scatter(*np.array([pos[c] for c in others]).T, s=70, marker="s",
               facecolors="none", edgecolors=TEXT2, linewidths=1.0, zorder=4)
    ax.scatter(*np.array([pos[c] for c in chosen]).T, s=230, marker="*",
               c=ORANGE, edgecolors=TEXT, linewidths=0.8, zorder=5)

    cbar = fig.colorbar(nodes, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Travel time to nearest selected facility (minutes)\n"
                   f"black line = response time T = {T:.1f} min")
    cbar.ax.axhline(T, color=TEXT, linewidth=1.5)
    ax.legend(handles=[
        Line2D([], [], marker="*", ls="", ms=13, mfc=ORANGE, mec=TEXT,
               label=f"Selected facility (optimal, k = {k})"),
        Line2D([], [], marker="s", ls="", ms=8, mfc="none", mec=TEXT2,
               label="Unselected candidate site"),
        Line2D([], [], marker="o", ls="", ms=7, mfc="#84b9f3", mec=TEXT,
               label="Covered centre (dark outline)"),
        Line2D([], [], marker="o", ls="", ms=7, mfc="#1b64be", mec="white",
               label="Uncovered centre"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=8)
    total = int(W.sum())
    ax.set_title(f"Synthetic road network: V = {V}, {G.number_of_edges()} "
                 f"roads, m = {len(city['candidates'])} candidates\n"
                 f"Optimal placement covers {best['objective']:,} of "
                 f"{total:,} people ({100 * best['objective'] / total:.1f}%)."
                 f" Node size = population.", fontsize=9, color=TEXT)
    save(fig, "fig1_network")
    print(f"  network: V={V}, E={G.number_of_edges()}, m={len(city['candidates'])}, "
          f"k={k}, T={T:.2f} min, optimum={best['objective']} of {total} "
          f"({100 * best['objective'] / total:.2f}%), "
          f"combinations={best['combinations']}")


# ---------------------------------------------------------------------------
# Figure 2: exhaustive-search scaling (two panels, no shared y-axis)
# ---------------------------------------------------------------------------

def fig2_exhaustive():
    df = pd.read_csv(RESULTS / "E2_exhaustive.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.4))
    colors = {3: BLUE, 4: ORANGE}
    jitter = {3: -0.25, 4: 0.25}   # spread the dots so both k are visible
    for k, g in df.groupby("k"):
        med = g.groupby("m")["runtime_ms"].median()
        ax1.scatter(g["m"] + jitter[k], g["runtime_ms"], s=16,
                    color=colors[k], alpha=0.75, edgecolors="white",
                    linewidths=0.6, zorder=3)
        ax1.plot(med.index, med.values, color=colors[k], lw=2, zorder=2)
        ax1.text(med.index[-1] + 0.6, med.values[-1], f"k = {k}",
                 color=TEXT, va="center", fontsize=9)
        combos = g.groupby("m")["combinations"].first()
        ax2.plot(combos.index, combos.values, color=colors[k], lw=2,
                 marker="o", ms=6, mec="white", mew=1.2)
        ax2.text(combos.index[-1] + 0.6, combos.values[-1], f"k = {k}",
                 color=TEXT, va="center", fontsize=9)
        for m, c in combos.items():
            print(f"  m={m:2d} k={k}: C(m,k)={c:6d}  runtime median "
                  f"{g[g.m == m].runtime_ms.median():8.3f} ms "
                  f"(range {g[g.m == m].runtime_ms.min():.3f}-"
                  f"{g[g.m == m].runtime_ms.max():.3f}), "
                  f"{1000 * g[g.m == m].runtime_ms.median() / c:.2f} us per "
                  f"combination")
    ms = sorted(df["m"].unique())
    for ax, title, ylabel in (
            (ax1, "(a) Measured runtime", "Runtime (ms, log scale)"),
            (ax2, "(b) Combinations evaluated", "C(m, k) (log scale)")):
        ax.set_yscale("log")
        ax.set_xticks(ms)
        ax.set_xlim(min(ms) - 1.5, max(ms) + 4)
        ax.set_xlabel("Candidate facilities m")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9, loc="left", color=TEXT)
    n_seeds = df["seed"].nunique()
    fig.suptitle(f"Recursive exhaustive search (dots: {n_seeds} seeds each; "
                 f"line: median; n = 5m centres)", fontsize=9, color=TEXT2)
    fig.tight_layout()
    save(fig, "fig2_exhaustive")


# ---------------------------------------------------------------------------
# Figure 3 (optional): preprocessing scaling
# ---------------------------------------------------------------------------

def fig3_preprocessing():
    df = pd.read_csv(RESULTS / "E1_preprocessing.csv")
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for density, color in (("sparse", BLUE), ("dense", ORANGE)):
        g = df[df.density == density]
        med = g.groupby("V")["runtime_ms"].median()
        ax.scatter(g["V"], g["runtime_ms"], s=16, color=color, alpha=0.75,
                   edgecolors="white", linewidths=0.6, zorder=3)
        ax.plot(med.index, med.values, color=color, lw=2)
        # Each road touches two nodes, so roads per node = 2E / V.
        ax.text(med.index[-1] * 1.07, med.values[-1],
                f"{density} (~{2 * g.E.median() / g.V.median():.1f} roads/node)",
                color=TEXT, va="center", fontsize=8)
        for V, t in med.items():
            print(f"  {density:6s} V={V:3d}: median {t:7.3f} ms "
                  f"(E median {g[g.V == V].E.median():.0f}, m = {V // 5})")
    ax.set_xscale("log"), ax.set_yscale("log")
    Vs = sorted(df["V"].unique())
    ax.set_xticks(Vs), ax.set_xticklabels(Vs)
    ax.minorticks_off()
    ax.set_xlim(Vs[0] * 0.85, Vs[-1] * 2.6)
    ax.set_xlabel("Nodes V (log scale; m = V/5 Dijkstra runs)")
    ax.set_ylabel("Preprocessing time (ms, log scale)")
    ax.set_title("Dijkstra from every candidate + coverage matrix",
                 fontsize=9, loc="left", color=TEXT)
    fig.tight_layout()
    save(fig, "fig3_preprocessing")


def main():
    print("Figure 1 (network):")
    fig1_network()
    print("Figure 2 (E2, exhaustive search):")
    fig2_exhaustive()
    print("Figure 3 (E1, preprocessing):")
    fig3_preprocessing()


if __name__ == "__main__":
    main()
