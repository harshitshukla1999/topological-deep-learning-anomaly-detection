"""
Step 18 - rewiring control: a random sensor complex with the same size as the real one.

Question it answers: does Branch B need the REAL sensor relations, or would any graph with the same
shape do just as well? If a random graph works as well, the relational structure is not what helps.

Degree-preserving rewiring (double-edge swaps): two edges (a, b) and (c, d) become (a, d) and (c, b).
Every sensor keeps exactly the same number of neighbours, and the number of edges stays the same,
but WHICH sensors are paired becomes random. The graph is kept connected when the real one is.
Triangles are then recomputed on the rewired graph: random graphs close fewer triangles, so the
rewired complex usually has fewer of them (reported, not hidden).

Everything downstream (edge signals, Branch B, scoring, fusion) is unchanged.
"""

import networkx as nx
import numpy as np

from src.complex import SensorGraph, SimplicialComplex, boundary_matrices, find_triangles

SWAPS_PER_EDGE = 10       # 10 x E successful swaps: enough to forget the real pairing


def rewire_graph(graph: SensorGraph, seed: int, swaps_per_edge: int = SWAPS_PER_EDGE) -> SensorGraph:
    """Degree-preserving random rewiring of a sensor graph (deterministic for a given seed)."""
    g = nx.Graph()
    g.add_nodes_from(range(graph.n_nodes))
    g.add_edges_from(map(tuple, graph.edges.tolist()))
    nswap = swaps_per_edge * graph.n_edges
    if nx.is_connected(g):
        nx.connected_double_edge_swap(g, nswap=nswap, seed=seed)
    else:
        nx.double_edge_swap(g, nswap=nswap, max_tries=100 * nswap, seed=seed)
    edges = np.array(sorted((min(a, b), max(a, b)) for a, b in g.edges()), dtype=np.int64).reshape(-1, 2)
    signed = graph.correlation[edges[:, 0], edges[:, 1]]
    return SensorGraph(n_nodes=graph.n_nodes, k=graph.k, min_abs_corr=graph.min_abs_corr, edges=edges,
                       weight=np.abs(signed), sign=np.where(signed < 0, -1, 1), correlation=graph.correlation)


def rewire_complex(c: SimplicialComplex, seed: int) -> SimplicialComplex:
    """Clique complex (edges + triangles) of a rewired copy of c's sensor graph."""
    graph = rewire_graph(c.graph, seed)
    triangles = find_triangles(graph)
    B1, B2 = boundary_matrices(graph, triangles)
    return SimplicialComplex(graph=graph, triangles=triangles, B1=B1, B2=B2)


def edges_kept(real: SensorGraph, rewired: SensorGraph) -> float:
    """Share of the real edges that survive rewiring (low = the pairing was really randomised)."""
    a = set(map(tuple, real.edges.tolist()))
    b = set(map(tuple, rewired.edges.tolist()))
    return len(a & b) / len(a)
