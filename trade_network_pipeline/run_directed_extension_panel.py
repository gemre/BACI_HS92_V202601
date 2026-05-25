from __future__ import annotations

import argparse
import random
from dataclasses import replace
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from config import build_default_config
from data_loader import load_year_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run directed-extension yearly analysis with a directed null benchmark.")
    parser.add_argument("--n-sims", type=int, default=20, help="Null simulations per year.")
    parser.add_argument("--years", type=int, nargs="*", default=list(range(1995, 2025)), help="Years to process.")
    parser.add_argument("--tag", type=str, default="analysis2", help="Optional filename tag.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output file.")
    return parser.parse_args()


def aggregate_directed_trade(year_data: pd.DataFrame) -> pd.DataFrame:
    if year_data.empty:
        return pd.DataFrame(columns=["exporter", "importer", "weight"])

    df = year_data.copy()
    df = df.loc[df["exporter"] != df["importer"]].copy()
    grouped = (
        df.groupby(["exporter", "importer"], as_index=False)
        .agg(weight=("trade_value", "sum"))
    )
    return grouped


def build_directed_graph(year_data: pd.DataFrame) -> nx.DiGraph:
    edges = aggregate_directed_trade(year_data)
    nodes = sorted(set(year_data["exporter"]).union(set(year_data["importer"])), key=str)

    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)

    if not edges.empty:
        positive_edges = edges.loc[edges["weight"] > 0, ["exporter", "importer"]]
        graph.add_edges_from(positive_edges.itertuples(index=False, name=None))

    return graph


def one_sided_mc_pvalue(null_values: np.ndarray, observed: float) -> float:
    if null_values.size == 0:
        return np.nan
    exceed = int(np.sum(null_values >= observed))
    return float((1 + exceed) / (null_values.size + 1))


def directed_null_draw(observed_digraph: nx.DiGraph, seed: int) -> nx.DiGraph:
    nodes = list(observed_digraph.nodes())
    out_deg = [observed_digraph.out_degree(n) for n in nodes]
    in_deg = [observed_digraph.in_degree(n) for n in nodes]

    multi = nx.directed_configuration_model(out_deg, in_deg, seed=seed)
    simple = nx.DiGraph(multi)
    simple.remove_edges_from(nx.selfloop_edges(simple))
    relabel = {idx: nodes[idx] for idx in range(len(nodes))}
    simple = nx.relabel_nodes(simple, relabel)
    simple.add_nodes_from(nodes)
    return simple


def triad_fields(graph: nx.DiGraph) -> dict[str, int]:
    if graph.number_of_nodes() < 3:
        return {"triad_030C": 0, "triad_030T": 0, "triad_120C": 0, "triad_300": 0}
    census = nx.triadic_census(graph)
    return {
        "triad_030C": int(census.get("030C", 0)),
        "triad_030T": int(census.get("030T", 0)),
        "triad_120C": int(census.get("120C", 0)),
        "triad_300": int(census.get("300", 0)),
    }


def compute_metrics(graph: nx.DiGraph) -> dict[str, float | int]:
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()

    reciprocity = nx.reciprocity(graph)
    reciprocity = float(reciprocity) if reciprocity is not None else 0.0

    undirected = graph.to_undirected()
    transitivity_undirected = float(nx.transitivity(undirected)) if undirected.number_of_nodes() > 2 else 0.0

    out_degrees = np.array([d for _, d in graph.out_degree()], dtype=float)
    in_degrees = np.array([d for _, d in graph.in_degree()], dtype=float)

    triads = triad_fields(graph)

    return {
        "n_nodes": int(n_nodes),
        "n_edges_directed": int(n_edges),
        "density_directed": float(nx.density(graph)) if n_nodes > 1 else 0.0,
        "avg_out_degree": float(np.mean(out_degrees)) if out_degrees.size else 0.0,
        "avg_in_degree": float(np.mean(in_degrees)) if in_degrees.size else 0.0,
        "reciprocity": reciprocity,
        "transitivity_undirected": transitivity_undirected,
        **triads,
    }


def main() -> None:
    args = parse_args()

    project_root = Path(__file__).resolve().parent
    out_file = project_root / "outputs" / "results" / f"analysis2_directed_extension_yearly_{int(args.n_sims)}sims_{args.tag}.csv"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    done_years: set[int] = set()
    rows: list[dict] = []
    if out_file.exists() and not args.overwrite:
        try:
            existing = pd.read_csv(out_file)
            if not existing.empty and "year" in existing.columns:
                rows = existing.to_dict(orient="records")
                done_years = {int(y) for y in existing["year"].dropna().tolist()}
                print(f"Resuming from {out_file} with {len(done_years)} completed years")
        except Exception as exc:
            print(f"Could not load existing output ({exc}). Starting fresh.")

    base_config = build_default_config(project_root)
    base_config = replace(base_config, years=tuple(int(y) for y in args.years))

    master_rng = random.Random(20260408)

    for year in sorted(base_config.years):
        if int(year) in done_years:
            continue

        year_data = load_year_data(year=int(year), config=base_config, preloaded_data=None)
        if year_data.empty:
            continue

        observed = build_directed_graph(year_data)
        obs_metrics = compute_metrics(observed)

        null_recip = []
        null_trans_u = []
        for _ in range(int(args.n_sims)):
            seed = master_rng.randint(1, 2_000_000_000)
            null_g = directed_null_draw(observed, seed=seed)
            # Only compute cheap metrics for null draws (skip expensive triadic census)
            r = nx.reciprocity(null_g)
            null_recip.append(float(r) if r is not None else 0.0)
            und = null_g.to_undirected()
            null_trans_u.append(float(nx.transitivity(und)) if und.number_of_nodes() > 2 else 0.0)

        null_recip_arr = np.array(null_recip, dtype=float)
        null_trans_arr = np.array(null_trans_u, dtype=float)

        row = {
            "year": int(year),
            **obs_metrics,
            "null_mean_reciprocity": float(np.mean(null_recip_arr)) if null_recip_arr.size else np.nan,
            "null_std_reciprocity": float(np.std(null_recip_arr, ddof=0)) if null_recip_arr.size else np.nan,
            "null_mean_transitivity_undirected": float(np.mean(null_trans_arr)) if null_trans_arr.size else np.nan,
            "null_std_transitivity_undirected": float(np.std(null_trans_arr, ddof=0)) if null_trans_arr.size else np.nan,
            "reciprocity_gap": float(obs_metrics["reciprocity"]) - (float(np.mean(null_recip_arr)) if null_recip_arr.size else np.nan),
            "transitivity_gap": float(obs_metrics["transitivity_undirected"]) - (float(np.mean(null_trans_arr)) if null_trans_arr.size else np.nan),
            "p_reciprocity_one_sided": one_sided_mc_pvalue(null_recip_arr, float(obs_metrics["reciprocity"])),
            "p_transitivity_one_sided": one_sided_mc_pvalue(null_trans_arr, float(obs_metrics["transitivity_undirected"])),
            "n_simulations": int(args.n_sims),
            "null_model": "directed_configuration_simple",
        }
        rows.append(row)

        checkpoint = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)
        checkpoint.to_csv(out_file, index=False)
        done_years.add(int(year))
        print(
            f"{year}: reciprocity={row['reciprocity']:.4f} (null={row['null_mean_reciprocity']:.4f}, p={row['p_reciprocity_one_sided']:.3f}) | "
            f"trans_u={row['transitivity_undirected']:.4f} (null={row['null_mean_transitivity_undirected']:.4f}, p={row['p_transitivity_one_sided']:.3f})"
        )

    out_df = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)
    out_df.to_csv(out_file, index=False)
    print(f"Saved directed extension results to {out_file}")
    print(f"Rows: {len(out_df)}")


if __name__ == "__main__":
    main()
