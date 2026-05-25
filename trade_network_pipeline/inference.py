"""Monte Carlo inference for clustering and triangle excess in yearly networks."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from config import NullModelConfig
from null_model import simulate_null_graphs


def _homophily_attributes_label(null_model: NullModelConfig) -> str:
    attrs = tuple(str(a) for a in null_model.homophily_attributes if str(a))
    if not attrs:
        attrs = (str(null_model.homophily_attribute),)
    return "|".join(attrs)


@dataclass
class YearlyInferenceResult:
    """Container for one-year observed-vs-null inference outputs."""

    summary: dict[str, float | int | str]
    simulation_draws: pd.DataFrame


def count_triangles(graph: nx.Graph) -> int:
    """Count undirected triangles."""
    if graph.number_of_nodes() < 3:
        return 0
    triangles_by_node = nx.triangles(graph)
    if isinstance(triangles_by_node, dict):
        return int(sum(triangles_by_node.values()) // 3)
    return int(triangles_by_node // 3)


def compute_z_score(observed: float, null_mean: float, null_std: float) -> float:
    """Compute z-score, guarding against zero standard deviation."""
    if null_std <= 0:
        return np.nan
    return float((observed - null_mean) / null_std)


def monte_carlo_p_value_one_sided(null_values: np.ndarray, observed_value: float) -> float:
    """One-sided p-value for H1: observed > null distribution.

    Uses a +1 correction for finite-simulation stability:
    p = (1 + sum(null >= observed)) / (B + 1)
    """
    b = len(null_values)
    if b == 0:
        return np.nan

    exceedances = int(np.sum(null_values >= observed_value))
    return float((1 + exceedances) / (b + 1))


def run_yearly_inference(
    year: int,
    observed_graph: nx.Graph,
    null_model: NullModelConfig,
    node_group_map: dict | None = None,
) -> YearlyInferenceResult:
    """Run Monte Carlo degree-sequence null-model inference for one year."""
    observed_triangles = float(count_triangles(observed_graph))
    observed_transitivity = float(nx.transitivity(observed_graph)) if observed_graph.number_of_nodes() > 2 else 0.0

    triangle_draws: list[float] = []
    transitivity_draws: list[float] = []

    for null_graph in simulate_null_graphs(
        observed_graph=observed_graph,
        n_simulations=null_model.n_simulations,
        method=null_model.method,
        seed=null_model.seed + year,
        edge_swap_multiplier=null_model.edge_swap_multiplier,
        edge_swap_max_tries_multiplier=null_model.edge_swap_max_tries_multiplier,
        node_group_map=node_group_map,
        homophily_default_group=null_model.homophily_default_group,
    ):
        triangle_draws.append(float(count_triangles(null_graph)))
        transitivity_draws.append(float(nx.transitivity(null_graph)) if null_graph.number_of_nodes() > 2 else 0.0)

    triangle_array = np.array(triangle_draws, dtype=float)
    transitivity_array = np.array(transitivity_draws, dtype=float)

    tri_null_mean = float(np.mean(triangle_array)) if triangle_array.size else np.nan
    tri_null_median = float(np.median(triangle_array)) if triangle_array.size else np.nan
    tri_null_std = float(np.std(triangle_array, ddof=0)) if triangle_array.size else np.nan
    tri_z = compute_z_score(observed_triangles, tri_null_mean, tri_null_std)
    tri_p = monte_carlo_p_value_one_sided(triangle_array, observed_triangles)

    trans_null_mean = float(np.mean(transitivity_array)) if transitivity_array.size else np.nan
    trans_null_median = float(np.median(transitivity_array)) if transitivity_array.size else np.nan
    trans_null_std = float(np.std(transitivity_array, ddof=0)) if transitivity_array.size else np.nan
    trans_z = compute_z_score(observed_transitivity, trans_null_mean, trans_null_std)
    trans_p = monte_carlo_p_value_one_sided(transitivity_array, observed_transitivity)

    summary = {
        "year": int(year),
        "null_method": str(null_model.method),
        "homophily_attribute": (
            _homophily_attributes_label(null_model)
            if str(null_model.method) == "edge_swap_homophily"
            else ""
        ),
        "observed_triangles": observed_triangles,
        "null_mean_triangles": tri_null_mean,
        "null_median_triangles": tri_null_median,
        "null_std_triangles": tri_null_std,
        "triangles_z_score": tri_z,
        "triangles_p_value_one_sided": tri_p,
        "triangles_reject_5pct": int(bool(tri_p < 0.05)) if not np.isnan(tri_p) else 0,
        "observed_transitivity": observed_transitivity,
        "null_mean_transitivity": trans_null_mean,
        "null_median_transitivity": trans_null_median,
        "null_std_transitivity": trans_null_std,
        "transitivity_z_score": trans_z,
        "transitivity_p_value_one_sided": trans_p,
        "transitivity_reject_5pct": int(bool(trans_p < 0.05)) if not np.isnan(trans_p) else 0,
        "n_simulations": int(null_model.n_simulations),
    }

    draws_df = pd.DataFrame(
        {
            "year": year,
            "simulation_id": np.arange(1, len(triangle_draws) + 1, dtype=int),
            "triangles": triangle_draws,
            "transitivity": transitivity_draws,
        }
    )

    return YearlyInferenceResult(summary=summary, simulation_draws=draws_df)
