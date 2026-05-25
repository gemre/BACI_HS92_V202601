"""Fast simulation-based country-pair link tendencies using saved edge files."""

from __future__ import annotations

import itertools
from pathlib import Path

import networkx as nx
import pandas as pd

from null_model import simulate_null_graphs


def load_country_name_map(root: Path) -> dict[int, str]:
    country_file = root / "country_codes_V202601.csv"
    cdf = pd.read_csv(country_file)
    return {int(r.country_code): str(r.country_name) for _, r in cdf.iterrows()}


def load_observed_graph_from_edges(edge_dir: Path, spec_name: str, year: int) -> nx.Graph:
    edge_file = edge_dir / f"edges_{spec_name}_{year}.csv"
    if not edge_file.exists():
        raise FileNotFoundError(f"Missing edge file: {edge_file}")

    edf = pd.read_csv(edge_file)
    g = nx.Graph()
    g.add_nodes_from(set(edf["country_i"]).union(set(edf["country_j"])))
    g.add_edges_from(zip(edf["country_i"], edf["country_j"]))
    return g


def compute_year_pair_tendencies(
    observed_g: nx.Graph,
    year: int,
    top_k: int,
    n_pair_sims: int,
    seed_base: int,
    country_name_map: dict[int, str],
) -> pd.DataFrame:
    degree_sorted = sorted(observed_g.degree(), key=lambda x: x[1], reverse=True)
    top_nodes = [n for n, _ in degree_sorted[:top_k]]
    pair_list = list(itertools.combinations(top_nodes, 2))
    pair_counts = {pair: 0 for pair in pair_list}

    for null_g in simulate_null_graphs(
        observed_graph=observed_g,
        n_simulations=n_pair_sims,
        method="configuration",
        seed=seed_base + int(year),
    ):
        for u, v in pair_list:
            if null_g.has_edge(u, v):
                pair_counts[(u, v)] += 1

    rows: list[dict] = []
    for u, v in pair_list:
        ku = observed_g.degree(u)
        kv = observed_g.degree(v)
        rows.append(
            {
                "year": int(year),
                "country_i": int(u),
                "country_j": int(v),
                "country_i_name": country_name_map.get(int(u), str(u)),
                "country_j_name": country_name_map.get(int(v), str(v)),
                "degree_i": int(ku),
                "degree_j": int(kv),
                "degree_sum": int(ku + kv),
                "observed_link": int(observed_g.has_edge(u, v)),
                "null_link_probability": pair_counts[(u, v)] / float(n_pair_sims),
                "n_pair_sims": int(n_pair_sims),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    pipeline_root = Path(__file__).resolve().parent
    output_results = pipeline_root / "outputs" / "results"
    output_results.mkdir(parents=True, exist_ok=True)

    edge_dir = pipeline_root / "outputs" / "edges"
    spec_name = "zz_notebook_all_years__all_products__th_positive__all_countries_1000sims"

    country_name_map = load_country_name_map(root)

    years = tuple(range(1995, 2025))
    top_k = 10
    n_pair_sims = 20
    seed_base = 2026

    all_rows: list[pd.DataFrame] = []
    for idx, yr in enumerate(years, start=1):
        print(f"[{idx}/{len(years)}] Year {yr}")
        g = load_observed_graph_from_edges(edge_dir, spec_name, yr)
        df = compute_year_pair_tendencies(
            observed_g=g,
            year=yr,
            top_k=top_k,
            n_pair_sims=n_pair_sims,
            seed_base=seed_base,
            country_name_map=country_name_map,
        )
        all_rows.append(df)

    pair_df = pd.concat(all_rows, ignore_index=True)
    pair_df["pair"] = pair_df["country_i_name"] + " - " + pair_df["country_j_name"]

    yearly_top = (
        pair_df.sort_values(["year", "null_link_probability"], ascending=[True, False])
        .groupby("year", as_index=False)
        .head(5)
        .copy()
    )

    prominence = (
        pair_df.groupby("pair", as_index=False)
        .agg(
            avg_null_link_probability=("null_link_probability", "mean"),
            min_null_link_probability=("null_link_probability", "min"),
            max_null_link_probability=("null_link_probability", "max"),
            observed_share=("observed_link", "mean"),
        )
        .sort_values("avg_null_link_probability", ascending=False)
    )

    base = output_results / "pair_link_tendencies_high_degree_1000run_fast"
    all_file = base.with_name(base.name + "__all_pairs.csv")
    top_file = base.with_name(base.name + "__yearly_top5.csv")
    prom_file = base.with_name(base.name + "__prominence.csv")

    pair_df.to_csv(all_file, index=False)
    yearly_top.to_csv(top_file, index=False)
    prominence.to_csv(prom_file, index=False)

    print("Done.")
    print(all_file)
    print(top_file)
    print(prom_file)


if __name__ == "__main__":
    main()
