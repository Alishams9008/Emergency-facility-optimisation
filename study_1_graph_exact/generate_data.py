"""Study 1: synthetic road networks ("cities") for emergency facility placement.

A city is a weighted, undirected graph:

    node  = a location (a population centre)
    edge  = a road
    weight on an edge = travel time along that road (always positive)

Every node has a population (a positive integer). About 20% of the nodes are
chosen as *candidate* facility sites. Every node is a demand centre, so the
number of centres n equals the number of nodes V.

Why a random geometric graph?
    Nodes are scattered at random in a 1 x 1 square, and two nodes get a road
    only if they are close to each other. That looks much more like a city
    than a fully random graph, where a road could join two far-apart places.

Everything is driven by an explicit ``seed``: the same seed always rebuilds
the same city, so every experiment can be reproduced exactly.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import networkx as nx
import numpy as np

# Average number of roads per location for the two densities we study.
DENSITY_DEGREE = {"sparse": 4.0, "dense": 8.0}


def radius_for_degree(V: int, avg_degree: float) -> float:
    """Connection radius that gives roughly ``avg_degree`` roads per node.

    In a random geometric graph each node connects to the others inside a
    circle of radius r. The circle has area pi * r^2, so on average it holds
    (V - 1) * pi * r^2 other nodes. Solving for r gives the formula below.
    (Nodes near the border of the square get slightly fewer neighbours.)
    """
    return math.sqrt(avg_degree / (math.pi * max(V - 1, 1)))


def make_city(V: int, density: str = "sparse", seed: int = 0,
              candidate_frac: float = 0.2, min_pop: int = 100,
              max_pop: int = 5000, minutes_per_unit: float = 60.0,
              connect: bool = True) -> dict:
    """Build one synthetic city.

    With few roads per node a random geometric graph often falls apart into
    separate "islands". A real city is one connected network, so by default
    (``connect=True``) the islands are joined with the shortest possible
    extra roads. Use ``connect=False`` to keep the islands, for example to
    test that unreachable centres are handled correctly.

    Travel time on a road = straight-line length * ``minutes_per_unit`` *
    a random congestion factor in [1.0, 1.5). So one unit of the map takes
    an hour at free speed, and some roads are slower than others.

    Returns a dict with:
        G           the NetworkX graph (edge attribute "weight" = minutes)
        adj         adjacency list: adj[u] = [(v, minutes), ...]
        pos         node -> (x, y) position, used for plotting
        W           int64 array of shape (V,), population of each node
        candidates  sorted int array of candidate facility nodes (size m)
        meta        every parameter needed to rebuild this city
    """
    if V < 2:
        raise ValueError("V must be at least 2")
    if density not in DENSITY_DEGREE:
        raise ValueError(f"density must be one of {list(DENSITY_DEGREE)}")

    rng = np.random.default_rng(seed)
    radius = radius_for_degree(V, DENSITY_DEGREE[density])
    # NetworkX takes its own seed; derive it from our generator so the whole
    # city still depends on ``seed`` alone.
    G = nx.random_geometric_graph(V, radius, seed=int(rng.integers(2**31)))
    pos = nx.get_node_attributes(G, "pos")
    added_roads = connect_components(G, pos) if connect else 0

    for u, v in G.edges():
        (x1, y1), (x2, y2) = pos[u], pos[v]
        length = math.hypot(x1 - x2, y1 - y2)
        congestion = 1.0 + 0.5 * rng.random()
        # max(..., 1e-6): two nodes at the exact same spot still get a
        # strictly positive travel time, which Dijkstra requires.
        G[u][v]["weight"] = max(length * minutes_per_unit * congestion, 1e-6)

    W = rng.integers(min_pop, max_pop + 1, size=V).astype(np.int64)
    m = max(1, round(candidate_frac * V))
    candidates = np.sort(rng.choice(V, size=m, replace=False))

    meta = {"V": V, "E": G.number_of_edges(), "density": density,
            "seed": seed, "radius": radius, "m": int(m), "n": V,
            "candidate_frac": candidate_frac, "min_pop": min_pop,
            "max_pop": max_pop, "minutes_per_unit": minutes_per_unit,
            "connect": connect, "added_roads": added_roads,
            "connected": nx.is_connected(G),
            "components": nx.number_connected_components(G)}
    return {"G": G, "adj": to_adjacency(G), "pos": pos, "W": W,
            "candidates": candidates, "meta": meta}


def connect_components(G: nx.Graph, pos: dict) -> int:
    """Join the islands of G into one network. Returns the number of roads
    added.

    Repeatedly take the island that contains node 0 and add one road from
    it to the closest node outside it (closest by straight-line distance),
    until everything is joined. Each step merges two islands, so with c
    islands exactly c - 1 roads are added. Cost per step: O(V^2) distance
    comparisons, which is fine for the sizes used here.
    """
    added = 0
    xy = np.array([pos[v] for v in range(G.number_of_nodes())])
    while not nx.is_connected(G):
        inside = np.zeros(len(xy), dtype=bool)
        inside[list(nx.node_connected_component(G, 0))] = True
        a, b = np.flatnonzero(inside), np.flatnonzero(~inside)
        d = np.linalg.norm(xy[a][:, None, :] - xy[b][None, :, :], axis=2)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        G.add_edge(int(a[i]), int(b[j]))       # weight is set by make_city
        added += 1
    return added


def to_adjacency(G: nx.Graph) -> list[list[tuple[int, float]]]:
    """Plain adjacency list for our own Dijkstra (no NetworkX inside it).

    Nodes must be labelled 0 .. V-1. For an undirected road u - v we store
    it in both directions.
    """
    V = G.number_of_nodes()
    if sorted(G.nodes()) != list(range(V)):
        raise ValueError("nodes must be labelled 0 .. V-1")
    adj: list[list[tuple[int, float]]] = [[] for _ in range(V)]
    for u, v, w in G.edges(data="weight"):
        if w is None or w <= 0:
            raise ValueError("every road needs a positive 'weight'")
        adj[u].append((v, float(w)))
        adj[v].append((u, float(w)))
    return adj


def from_edges(V: int, edges) -> nx.Graph:
    """Small hand-built graphs for tests: edges = [(u, v, minutes), ...]."""
    G = nx.Graph()
    G.add_nodes_from(range(V))
    G.add_weighted_edges_from(edges)
    return G


# ---------------------------------------------------------------------------
# Saving instances in the shared format (project plan, section 14)
# ---------------------------------------------------------------------------

def save_instance(path, A, W, k, meta=None) -> None:
    """Write ``<name>.npz`` (keys A, W, k) and, if given, ``<name>.json``."""
    path = Path(path).with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, A=np.asarray(A, dtype=bool),
             W=np.asarray(W, dtype=np.int64), k=np.int64(k))
    if meta is not None:
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def load_instance(path):
    """Read an ``.npz`` instance back. Returns (A, W, k)."""
    with np.load(Path(path).with_suffix(".npz")) as data:
        return data["A"].astype(bool), data["W"].astype(np.int64), \
            int(data["k"])
