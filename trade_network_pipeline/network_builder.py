"""Network construction for yearly bilateral trade data."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from config import PipelineConfig


@dataclass
class YearlyNetwork:
    """Container for all network representations of one year."""

    year: int
    nodes: list[str]
    weighted_edges: pd.DataFrame
    binary_edges: pd.DataFrame
    adjacency_matrix: pd.DataFrame
    graph: nx.Graph
    threshold_used: float


def aggregate_undirected_trade(year_data: pd.DataFrame) -> pd.DataFrame:
    """Aggregate directed trade flows into undirected pair weights.

    For unordered pair (i, j):
    W_ij = X_ij + X_ji
    """
    if year_data.empty:
        return pd.DataFrame(columns=["country_i", "country_j", "weight"])

    df = year_data.copy()

    # Exclude self-links at this stage to avoid inflated loops.
    df = df.loc[df["exporter"] != df["importer"]].copy()

    exporter = df["exporter"].to_numpy()
    importer = df["importer"].to_numpy()

    if np.issubdtype(exporter.dtype, np.number) and np.issubdtype(importer.dtype, np.number):
        country_i = np.minimum(exporter, importer)
        country_j = np.maximum(exporter, importer)
    else:
        choose_exporter = exporter <= importer
        country_i = np.where(choose_exporter, exporter, importer)
        country_j = np.where(choose_exporter, importer, exporter)

    pair_df = pd.DataFrame(
        {
            "country_i": country_i,
            "country_j": country_j,
            "weight": df["trade_value"].to_numpy(),
        }
    )

    grouped = pair_df.groupby(["country_i", "country_j"], as_index=False).agg(weight=("weight", "sum"))

    return grouped


def compute_threshold_value(weights: pd.Series, config: PipelineConfig) -> float:
    """Compute threshold value based on rule in configuration."""
    threshold = config.threshold

    if weights.empty:
        return 0.0

    if threshold.rule == "positive":
        return 0.0
    if threshold.rule == "fixed":
        return float(threshold.value)
    if threshold.rule == "percentile":
        return float(weights.quantile(threshold.percentile / 100.0))

    raise ValueError(f"Unknown threshold rule: {threshold.rule}")


def build_yearly_network(year_data: pd.DataFrame, year: int, config: PipelineConfig) -> YearlyNetwork:
    """Build weighted and binary undirected networks for one year."""
    weighted_edges = aggregate_undirected_trade(year_data)

    # Keep country universe for the year even if thresholding later drops all links.
    node_set = sorted(set(year_data["exporter"]).union(set(year_data["importer"])), key=str)

    threshold_value = compute_threshold_value(weighted_edges["weight"], config)

    if config.threshold.rule == "percentile":
        mask = weighted_edges["weight"] >= threshold_value
    else:
        mask = weighted_edges["weight"] > threshold_value

    binary_edges = weighted_edges.loc[mask, ["country_i", "country_j", "weight"]].copy()
    binary_edges["link"] = 1

    graph = nx.Graph()
    graph.add_nodes_from(node_set)

    graph.add_edges_from(binary_edges[["country_i", "country_j"]].itertuples(index=False, name=None))

    adjacency = nx.to_pandas_adjacency(graph, nodelist=node_set, dtype=np.dtype("int64"))

    return YearlyNetwork(
        year=year,
        nodes=node_set,
        weighted_edges=weighted_edges,
        binary_edges=binary_edges,
        adjacency_matrix=adjacency,
        graph=graph,
        threshold_used=threshold_value,
    )
