"""Descriptive network statistics for yearly trade graphs."""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np


def _triangle_count(graph: nx.Graph) -> int:
    """Return number of undirected triangles in a simple graph."""
    if graph.number_of_nodes() < 3:
        return 0
    triangles_by_node = nx.triangles(graph)
    if isinstance(triangles_by_node, dict):
        return int(sum(triangles_by_node.values()) // 3)
    return int(triangles_by_node // 3)


def degree_distribution_summary(graph: nx.Graph) -> dict[str, float]:
    """Compute compact degree distribution summary statistics."""
    degrees = np.array([degree for _, degree in graph.degree()], dtype=float)

    if degrees.size == 0:
        return {
            "degree_min": 0.0,
            "degree_max": 0.0,
            "degree_mean": 0.0,
            "degree_median": 0.0,
            "degree_std": 0.0,
            "degree_p25": 0.0,
            "degree_p75": 0.0,
        }

    return {
        "degree_min": float(np.min(degrees)),
        "degree_max": float(np.max(degrees)),
        "degree_mean": float(np.mean(degrees)),
        "degree_median": float(np.median(degrees)),
        "degree_std": float(np.std(degrees, ddof=0)),
        "degree_p25": float(np.percentile(degrees, 25)),
        "degree_p75": float(np.percentile(degrees, 75)),
    }


def compute_descriptive_statistics(graph: nx.Graph, year: int) -> dict[str, Any]:
    """Compute all required descriptive network statistics for one year."""
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()

    avg_degree = (2.0 * n_edges / n_nodes) if n_nodes > 0 else 0.0
    transitivity = float(nx.transitivity(graph)) if n_nodes > 2 else 0.0
    n_triangles = _triangle_count(graph)

    n_components = nx.number_connected_components(graph) if n_nodes > 0 else 0
    largest_component_size = 0
    if n_nodes > 0 and n_components > 0:
        largest_component_size = len(max(nx.connected_components(graph), key=len))

    assortativity = np.nan
    if n_edges > 0:
        try:
            assortativity = float(nx.degree_assortativity_coefficient(graph))
        except Exception:
            assortativity = np.nan

    degree_stats = degree_distribution_summary(graph)

    summary: dict[str, Any] = {
        "year": year,
        "n_nodes": int(n_nodes),
        "n_edges": int(n_edges),
        "density": float(nx.density(graph)) if n_nodes > 1 else 0.0,
        "avg_degree": float(avg_degree),
        "transitivity": transitivity,
        "triangles": int(n_triangles),
        "n_connected_components": int(n_components),
        "largest_component_size": int(largest_component_size),
        "degree_assortativity": assortativity,
    }

    summary.update(degree_stats)
    return summary
