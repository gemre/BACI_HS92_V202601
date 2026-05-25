"""Compute simulation-based country-pair link tendencies for high-degree countries.

This runs outside the notebook kernel and writes CSV outputs that can be loaded in Analysis_2.ipynb.
"""

from __future__ import annotations

import itertools
from dataclasses import replace
from pathlib import Path

import networkx as nx
import pandas as pd

from config import DEFAULT_CONFIG
from data_loader import load_year_data
from network_builder import build_yearly_network
from null_model import simulate_null_graphs


def load_country_name_map(root: Path) -> dict[int, str]:
    country_file = root / "country_codes_V202601.csv"
    cdf = pd.read_csv(country_file)
    return {int(r.country_code): str(r.country_name) for _, r in cdf.iterrows()}


def compute_year_pair_tendencies(
    year: int,
    top_k: int,
    n_pair_sims: int,
    seed_base: int,
    country_name_map: dict[int, str],
) -> pd.DataFrame:
    cfg = replace(DEFAULT_CONFIG, years=(year,))
    year_df = load_year_data(year, cfg)
    yearly_network = build_yearly_network(year_df, year, cfg)
    observed_g = yearly_network.graph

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
    outputs = Path(__file__).resolve().parent / "outputs" / "results"
    outputs.mkdir(parents=True, exist_ok=True)

    country_name_map = load_country_name_map(root)

    years = tuple(range(1995, 2025))
    top_k = 10
    n_pair_sims = 80
    seed_base = 2026

    all_rows: list[pd.DataFrame] = []
    for idx, yr in enumerate(years, start=1):
        print(f"[{idx}/{len(years)}] Year {yr}")
        df = compute_year_pair_tendencies(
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

    base = outputs / "pair_link_tendencies_high_degree_1000run"
    pair_df.to_csv(base.with_name(base.name + "__all_pairs.csv"), index=False)
    yearly_top.to_csv(base.with_name(base.name + "__yearly_top5.csv"), index=False)
    prominence.to_csv(base.with_name(base.name + "__prominence.csv"), index=False)

    print("Done.")
    print(base.with_name(base.name + "__all_pairs.csv"))
    print(base.with_name(base.name + "__yearly_top5.csv"))
    print(base.with_name(base.name + "__prominence.csv"))


if __name__ == "__main__":
    main()
