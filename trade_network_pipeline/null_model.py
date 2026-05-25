"""Null-model simulation for degree-sequence-conditioned random graphs.

Notes on approximation
----------------------
Exact uniform sampling over all simple graphs with a fixed degree sequence is difficult.
This module uses practical approximations:
1) Build an initial simple graph with Havel-Hakimi from the observed degree sequence.
2) Randomize that graph with degree-preserving double-edge swaps.

This preserves the exact degree sequence and keeps graphs simple.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable

import networkx as nx


def _build_havel_hakimi_graph_like(graph: nx.Graph) -> nx.Graph:
    """Create a simple graph with the same degree sequence and node labels."""
    node_labels = list(graph.nodes())
    degree_sequence = [graph.degree(node) for node in node_labels]

    generated = nx.havel_hakimi_graph(degree_sequence, create_using=nx.Graph())
    relabel_map = {idx: node_labels[idx] for idx in range(len(node_labels))}
    generated = nx.relabel_nodes(generated, relabel_map)

    return generated


def _configuration_model_simple_like(graph: nx.Graph, seed: int) -> nx.Graph:
    """Fallback approximate generator using configuration model simplification.

    Warning: after removing loops/multiedges, the degree sequence may change.
    """
    node_labels = list(graph.nodes())
    degree_sequence = [graph.degree(node) for node in node_labels]

    multigraph = nx.configuration_model(degree_sequence, seed=seed)
    simple_graph = nx.Graph(multigraph)
    simple_graph.remove_edges_from(nx.selfloop_edges(simple_graph))

    relabel_map = {idx: node_labels[idx] for idx in range(len(node_labels))}
    return nx.relabel_nodes(simple_graph, relabel_map)


def _group_pair(node_u, node_v, node_group_map: dict, default_group: str) -> tuple[str, str]:
    """Return an ordered group-pair label for an undirected edge."""
    group_u = str(node_group_map.get(node_u, default_group))
    group_v = str(node_group_map.get(node_v, default_group))
    return tuple(sorted((group_u, group_v)))


def _double_edge_swap_homophily_preserving(
    graph: nx.Graph,
    *,
    node_group_map: dict,
    nswap: int,
    max_tries: int,
    seed: int,
    default_group: str,
) -> nx.Graph:
    """Degree-preserving swap that also preserves group-pair edge counts.

    The swap is accepted only when the multiset of group-pair labels is unchanged.
    """
    if graph.number_of_edges() < 2 or nswap <= 0:
        return graph

    rng = random.Random(seed)
    edges = list(graph.edges())
    if len(edges) < 2:
        return graph

    swaps_done = 0
    tries = 0

    while swaps_done < nswap and tries < max_tries:
        tries += 1

        (u, v), (x, y) = rng.sample(edges, 2)

        # Swaps require four distinct endpoints to remain simple.
        if len({u, v, x, y}) < 4:
            continue

        old_pairs = Counter(
            [
                _group_pair(u, v, node_group_map=node_group_map, default_group=default_group),
                _group_pair(x, y, node_group_map=node_group_map, default_group=default_group),
            ]
        )

        candidate_rewirings = [((u, x), (v, y)), ((u, y), (v, x))]
        rng.shuffle(candidate_rewirings)

        accepted = False
        for (a, b), (c, d) in candidate_rewirings:
            if a == b or c == d:
                continue
            if graph.has_edge(a, b) or graph.has_edge(c, d):
                continue

            new_pairs = Counter(
                [
                    _group_pair(a, b, node_group_map=node_group_map, default_group=default_group),
                    _group_pair(c, d, node_group_map=node_group_map, default_group=default_group),
                ]
            )
            if new_pairs != old_pairs:
                continue

            graph.remove_edge(u, v)
            graph.remove_edge(x, y)
            graph.add_edge(a, b)
            graph.add_edge(c, d)
            swaps_done += 1

            edges = list(graph.edges())
            accepted = True
            break

        if not accepted:
            continue

    return graph


def simulate_null_graphs(
    observed_graph: nx.Graph,
    n_simulations: int,
    method: str = "edge_swap",
    seed: int = 0,
    edge_swap_multiplier: int = 10,
    edge_swap_max_tries_multiplier: int = 20,
    node_group_map: dict | None = None,
    homophily_default_group: str = "UNKNOWN",
) -> Iterable[nx.Graph]:
    """Yield null graphs for Monte Carlo inference.

    Parameters
    ----------
    observed_graph:
        Observed simple undirected graph.
    n_simulations:
        Number of Monte Carlo draws.
    method:
        "edge_swap" (recommended) or "configuration".
    seed:
        Master random seed.
    edge_swap_multiplier:
        Number of swaps relative to number of edges.
    edge_swap_max_tries_multiplier:
        Max tries multiplier used by NetworkX swap routine.
    node_group_map:
        Optional node -> group mapping used only when method="edge_swap_homophily".
    homophily_default_group:
        Group label used if a node is missing from node_group_map.
    """
    rng = random.Random(seed)

    n_edges = observed_graph.number_of_edges()
    if n_edges == 0:
        for _ in range(n_simulations):
            yield observed_graph.copy()
        return

    for simulation_idx in range(n_simulations):
        simulation_seed = rng.randint(1, 2_000_000_000)

        if method == "configuration":
            yield _configuration_model_simple_like(observed_graph, seed=simulation_seed)
            continue

        if method == "edge_swap_homophily":
            # Start from observed graph so preserved group-mixing counts match observed counts.
            base_graph = observed_graph.copy()
        else:
            base_graph = _build_havel_hakimi_graph_like(observed_graph)

        n_swaps = max(1, edge_swap_multiplier * n_edges)
        max_tries = max(n_swaps + 1, edge_swap_max_tries_multiplier * n_swaps)

        try:
            if method == "edge_swap_homophily":
                randomized = _double_edge_swap_homophily_preserving(
                    base_graph,
                    node_group_map=node_group_map or {},
                    nswap=n_swaps,
                    max_tries=max_tries,
                    seed=simulation_seed,
                    default_group=homophily_default_group,
                )
            else:
                randomized = nx.double_edge_swap(
                    base_graph,
                    nswap=n_swaps,
                    max_tries=max_tries,
                    seed=simulation_seed,
                )
            yield randomized
        except Exception:
            # Safe fallback if swaps fail on sparse/constrained degree sequences.
            yield _configuration_model_simple_like(observed_graph, seed=simulation_seed + simulation_idx)
