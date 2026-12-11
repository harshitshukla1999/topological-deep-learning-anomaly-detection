"""
Day 2 - The sensor complex: the topological structure the project is built on.

Step 6 - Sensor graph (this part)
    Sensors are nodes. Two sensors are joined by an edge when they move together strongly in
    normal operation, measured by the absolute Pearson correlation on the FIT split only
    (first 80% of training data). No validation or test data is used, so the structure never
    sees the future.

    k-nearest-neighbour rule: each sensor keeps its k most correlated partners, and an edge is
    kept if EITHER end chose the other (union). Every sensor therefore has at least k neighbours,
    so no sensor is left isolated, while weakly related pairs are left out.

    Absolute correlation is used because a strong negative link (one sensor rises as another
    falls) is just as much a relationship as a positive one. The sign is kept for reference.

    Optional minimum strength (min_abs_corr): after the k-nearest step, edges weaker than this are
    removed. A sensor left with no strong partner becomes isolated: it is still watched by
    Branch A, just not by the topology. Whether to use it is decided in step 10 with a
    training-only stability test; the default (None) keeps every k-nearest edge.

Step 7 - Triangles
    A triangle is three sensors that are ALL joined to each other (a 3-clique), e.g. three
    sensors that rise and fall together. Filling every 3-clique gives a clique complex:
    nodes (0-simplices), edges (1-simplices) and triangles (2-simplices).
    Each triangle is stored once as (i, j, k) with i < j < k, together with the indices of its
    three edges (i,j), (i,k), (j,k) in the edge list, which step 8 needs for B2.

Step 8 - Boundary matrices and Hodge Laplacians
    Every edge gets a fixed direction, low index -> high index (i -> j for i < j), and every
    triangle the direction i -> j -> k. Boundary matrices record how simplices fit together:

        B1 (N x E):  edge (i, j) -> -1 at its start sensor i, +1 at its end sensor j
        B2 (E x T):  triangle (i, j, k) -> +1 on edge (i,j), -1 on edge (i,k), +1 on edge (j,k)
                     (its boundary is the loop i -> j -> k -> i; edge (i,k) is walked backwards)

    Hodge Laplacians built from them:
        L0       = B1 B1^T          the ordinary graph Laplacian (degree minus adjacency)
        L1_down  = B1^T B1          links edges that SHARE A SENSOR
        L1_up    = B2 B2^T          links edges that SHARE A TRIANGLE  <- the higher-order part
        L1       = L1_down + L1_up

    Facts every correct construction must satisfy (checked in scripts/check_step8.py):
        B1 B2 = 0 (the boundary of a boundary is zero); zero eigenvalues of L0 = connected parts;
        zero eigenvalues of L1 = loops not filled by triangles; N - E + T = b0 - b1 + b2.

Step 9 - Edge signals (what Branch B reads)
    For every window and every edge (i, j), two numbers describe how the two sensors moved
    together inside that window:
        correlation  corr(x_i, x_j) over the window's 100 steps, in [-1, 1].
                     Same value whichever way the edge points.
        lead-lag     ( corr(x_i[t], x_j[t+1]) - corr(x_j[t], x_i[t+1]) ) / 2, in [-1, 1].
                     Positive = sensor i tends to move one step BEFORE sensor j.
                     It flips sign when the edge direction flips, so it is a genuine flow on
                     the oriented edge and fits the signed Hodge operators of step 8.
    A sensor that is flat inside a window gets 0 for both (not NaN).

Step 10 - Choosing k and option A/B (see experiments/e2_complex_selection.py)
    Decided with the FIT split only: split the fit split into two halves in time, build the
    complex on each half, and measure how many edges both halves agree on (Jaccard overlap)
    BEYOND what two unrelated graphs of the same size would share by chance. Among settings where
    (i) no sensor is left isolated on any machine and (ii) at least half the edges lie in a
    triangle, the most stable is k = 3 with no minimum strength (DEFAULT_K, DEFAULT_MIN_ABS_CORR).
    A first version of the rule ranked by raw overlap, which favours dense graphs, and picked
    k = 8; that version was corrected and both are logged (see the experiment's docstring).
"""

from dataclasses import dataclass

import numpy as np

# Chosen in step 10 (experiments/e2_complex_selection.py): the k whose edges are most stable
# ABOVE CHANCE between the two halves of the fit split, with no isolated sensors.
DEFAULT_K = 3
DEFAULT_MIN_ABS_CORR = None


@dataclass
class SensorGraph:
    """Undirected sensor graph. Edges are stored once, as (i, j) with i < j, in sorted order."""

    n_nodes: int                 # N, number of kept sensors
    k: int                       # neighbours chosen per sensor
    min_abs_corr: float | None   # minimum |correlation| kept (None = k-nearest only)
    edges: np.ndarray            # (E, 2) int, i < j, sorted
    weight: np.ndarray           # (E,) absolute correlation of each edge
    sign: np.ndarray             # (E,) +1 or -1: direction of the correlation
    correlation: np.ndarray      # (N, N) signed correlation matrix it was built from

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    def adjacency(self) -> np.ndarray:
        """(N, N) 0/1 symmetric adjacency matrix."""
        a = np.zeros((self.n_nodes, self.n_nodes), dtype=np.int64)
        a[self.edges[:, 0], self.edges[:, 1]] = 1
        a[self.edges[:, 1], self.edges[:, 0]] = 1
        return a

    def degrees(self) -> np.ndarray:
        return self.adjacency().sum(axis=1)

    def n_components(self) -> int:
        """Number of connected parts of the graph (simple union-find)."""
        parent = list(range(self.n_nodes))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i, j in self.edges:
            parent[find(i)] = find(j)
        return len({find(x) for x in range(self.n_nodes)})


def correlation_matrix(series: np.ndarray) -> np.ndarray:
    """(N, N) Pearson correlation. A sensor with zero variance in `series` gets correlation 0
    with every other sensor (instead of NaN), and 1 with itself."""
    x = series - series.mean(axis=0)
    std = x.std(axis=0)
    safe = np.where(std > 0, std, 1.0)
    c = (x.T @ x) / len(series) / np.outer(safe, safe)
    c[:, std == 0] = 0.0
    c[std == 0, :] = 0.0
    np.fill_diagonal(c, 1.0)
    return np.clip(c, -1.0, 1.0)


def knn_graph(correlation: np.ndarray, k: int = DEFAULT_K, min_abs_corr: float | None = None) -> SensorGraph:
    """Builds the union k-nearest-neighbour graph from a correlation matrix.

    min_abs_corr: if given, edges with |correlation| below it are removed afterwards (option B).
    """
    n = correlation.shape[0]
    if not 1 <= k < n:
        raise ValueError(f"k must be between 1 and {n - 1}, got {k}")
    strength = np.abs(correlation).astype(float)
    np.fill_diagonal(strength, -np.inf)                       # a sensor never picks itself
    chosen = set()
    for i in range(n):
        # stable sort: on ties the lower sensor index wins, so the graph is deterministic
        for j in np.argsort(-strength[i], kind="stable")[:k]:
            chosen.add((min(i, int(j)), max(i, int(j))))
    if min_abs_corr is not None:
        chosen = {(i, j) for i, j in chosen if abs(correlation[i, j]) >= min_abs_corr}
    edges = np.array(sorted(chosen), dtype=np.int64).reshape(-1, 2)
    signed = correlation[edges[:, 0], edges[:, 1]]
    return SensorGraph(n_nodes=n, k=k, min_abs_corr=min_abs_corr, edges=edges, weight=np.abs(signed),
                       sign=np.where(signed < 0, -1, 1), correlation=correlation)


def build_sensor_graph(fit_series: np.ndarray, k: int = DEFAULT_K,
                       min_abs_corr: float | None = None) -> SensorGraph:
    """Sensor graph from the FIT split only (pass splits.fit)."""
    return knn_graph(correlation_matrix(fit_series), k, min_abs_corr)


# ---------------------------------------------------------------------------------------------
# Step 7 - Triangles
# ---------------------------------------------------------------------------------------------


@dataclass
class Triangles:
    """All 3-cliques of a graph."""

    nodes: np.ndarray      # (T, 3) int, sensors (i, j, k) with i < j < k, sorted
    edges: np.ndarray      # (T, 3) int, edge indices of (i,j), (i,k), (j,k) in graph.edges

    @property
    def n_triangles(self) -> int:
        return len(self.nodes)


def find_triangles(graph: SensorGraph) -> Triangles:
    """Finds every triangle once: for each edge (i, j), every common neighbour k > j closes one."""
    neighbours = [set() for _ in range(graph.n_nodes)]
    for i, j in graph.edges:
        neighbours[i].add(int(j))
        neighbours[j].add(int(i))
    index = {(int(i), int(j)): e for e, (i, j) in enumerate(graph.edges)}
    nodes, edges = [], []
    for i, j in graph.edges:
        i, j = int(i), int(j)
        for k in sorted(neighbours[i] & neighbours[j]):
            if k > j:
                nodes.append((i, j, k))
                edges.append((index[(i, j)], index[(i, k)], index[(j, k)]))
    order = np.lexsort(np.array(nodes).T[::-1]) if nodes else np.array([], dtype=np.int64)
    nodes = np.array(nodes, dtype=np.int64).reshape(-1, 3)[order]
    edges = np.array(edges, dtype=np.int64).reshape(-1, 3)[order]
    return Triangles(nodes=nodes, edges=edges)


# ---------------------------------------------------------------------------------------------
# Step 8 - Boundary matrices and Hodge Laplacians
# ---------------------------------------------------------------------------------------------


@dataclass
class SimplicialComplex:
    """Nodes, edges and triangles of the sensor complex, with its boundary matrices and Laplacians."""

    graph: SensorGraph
    triangles: Triangles
    B1: np.ndarray        # (N, E) node-edge boundary matrix, entries -1, 0, +1
    B2: np.ndarray        # (E, T) edge-triangle boundary matrix, entries -1, 0, +1

    @property
    def n_nodes(self) -> int:
        return self.graph.n_nodes

    @property
    def n_edges(self) -> int:
        return self.graph.n_edges

    @property
    def n_triangles(self) -> int:
        return self.triangles.n_triangles

    @property
    def L0(self) -> np.ndarray:
        return self.B1 @ self.B1.T

    @property
    def L1_down(self) -> np.ndarray:
        return self.B1.T @ self.B1

    @property
    def L1_up(self) -> np.ndarray:
        return self.B2 @ self.B2.T

    @property
    def L1(self) -> np.ndarray:
        return self.L1_down + self.L1_up

    def betti_numbers(self, tol: float = 1e-8) -> tuple:
        """(b0, b1, b2): connected parts, loops not filled by triangles, enclosed hollow shapes."""
        r1 = int(np.linalg.matrix_rank(self.B1.astype(float), tol=tol)) if self.n_edges else 0
        r2 = int(np.linalg.matrix_rank(self.B2.astype(float), tol=tol)) if self.n_triangles else 0
        return self.n_nodes - r1, self.n_edges - r1 - r2, self.n_triangles - r2


def boundary_matrices(graph: SensorGraph, triangles: Triangles):
    """B1 (N x E) and B2 (E x T) with orientations i -> j and i -> j -> k (i < j < k)."""
    B1 = np.zeros((graph.n_nodes, graph.n_edges), dtype=np.int64)
    cols = np.arange(graph.n_edges)
    B1[graph.edges[:, 0], cols] = -1
    B1[graph.edges[:, 1], cols] = 1
    B2 = np.zeros((graph.n_edges, triangles.n_triangles), dtype=np.int64)
    cols = np.arange(triangles.n_triangles)
    B2[triangles.edges[:, 0], cols] = 1    # edge (i, j)
    B2[triangles.edges[:, 1], cols] = -1   # edge (i, k), walked backwards
    B2[triangles.edges[:, 2], cols] = 1    # edge (j, k)
    return B1, B2


def build_complex(fit_series: np.ndarray, k: int = DEFAULT_K,
                  min_abs_corr: float | None = None) -> SimplicialComplex:
    """Full sensor complex from the FIT split only (pass splits.fit)."""
    graph = build_sensor_graph(fit_series, k, min_abs_corr)
    triangles = find_triangles(graph)
    B1, B2 = boundary_matrices(graph, triangles)
    return SimplicialComplex(graph=graph, triangles=triangles, B1=B1, B2=B2)


def scaled(laplacian: np.ndarray) -> np.ndarray:
    """Laplacian divided by its largest eigenvalue, so its eigenvalues lie in [0, 1].
    Keeps a neural network layer that multiplies by it numerically stable (used in Branch B)."""
    top = float(np.linalg.eigvalsh(laplacian.astype(float)).max()) if laplacian.size else 0.0
    return laplacian / top if top > 0 else laplacian.astype(float)


# ---------------------------------------------------------------------------------------------
# Step 9 - Edge signals
# ---------------------------------------------------------------------------------------------

EDGE_FEATURES = ("correlation", "lead_lag")


def _standardize_time(x: np.ndarray) -> np.ndarray:
    """Z-scores every (window, sensor) series over time. Flat series become all zeros."""
    x = x - x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return np.divide(x, std, out=np.zeros_like(x), where=std > 0)


def edge_signals(windows: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """(B, L, N) windows + (E, 2) edges -> (B, E, 2) [correlation, lead-lag] per edge, float32."""
    w = np.asarray(windows, dtype=np.float64)
    L = w.shape[1]
    z = _standardize_time(w)
    corr = np.einsum("bti,btj->bij", z, z) / L                        # (B, N, N)
    early = _standardize_time(w[:, :-1])
    late = _standardize_time(w[:, 1:])
    ahead = np.einsum("bti,btj->bij", early, late) / (L - 1)          # [i, j] = corr(x_i[t], x_j[t+1])
    lead = (ahead - np.swapaxes(ahead, 1, 2)) / 2
    i, j = edges[:, 0], edges[:, 1]
    out = np.stack([corr[:, i, j], lead[:, i, j]], axis=-1)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def edge_signal_batches(window_set, edges: np.ndarray, batch_size: int = 512):
    """Yields (window indices, (B, E, 2) edge signals) over a WindowSet, in time order."""
    for idx, w in window_set.batches(batch_size):
        yield idx, edge_signals(w, edges)
