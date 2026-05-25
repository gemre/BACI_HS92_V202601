"""Optional dyad-level panel construction for dynamic exploratory analysis."""

from __future__ import annotations

from itertools import combinations

import networkx as nx
import pandas as pd


def build_dyadic_panel(year_to_graph: dict[int, nx.Graph], years: list[int]) -> pd.DataFrame:
    """Build dyadic panel with lagged network covariates.

    For each year t >= second year and unordered pair (i, j):
    - D_ij,t: link indicator in year t
    - common_neighbors_ij,t-1
    - degree_i,t-1
    - degree_j,t-1

    Notes
    -----
    This can become computationally heavy for large country sets because pair count is
    n(n-1)/2 per year. For larger samples, use country filters or optimize via sparse
    adjacency operations.
    """
    rows: list[dict[str, int | str]] = []

    years_sorted = sorted(year for year in years if year in year_to_graph)
    for idx in range(1, len(years_sorted)):
        year_t = years_sorted[idx]
        year_tm1 = years_sorted[idx - 1]

        graph_t = year_to_graph[year_t]
        graph_tm1 = year_to_graph[year_tm1]

        nodes_t = sorted(graph_t.nodes())

        for country_i, country_j in combinations(nodes_t, 2):
            link_t = int(graph_t.has_edge(country_i, country_j))
            degree_i_tm1 = int(graph_tm1.degree(country_i)) if country_i in graph_tm1 else 0
            degree_j_tm1 = int(graph_tm1.degree(country_j)) if country_j in graph_tm1 else 0

            if country_i in graph_tm1 and country_j in graph_tm1:
                common_neighbors_tm1 = len(list(nx.common_neighbors(graph_tm1, country_i, country_j)))
            else:
                common_neighbors_tm1 = 0

            rows.append(
                {
                    "year": int(year_t),
                    "country_i": str(country_i),
                    "country_j": str(country_j),
                    "link_t": int(link_t),
                    "common_neighbors_tm1": int(common_neighbors_tm1),
                    "degree_i_tm1": int(degree_i_tm1),
                    "degree_j_tm1": int(degree_j_tm1),
                }
            )

    return pd.DataFrame(rows)
