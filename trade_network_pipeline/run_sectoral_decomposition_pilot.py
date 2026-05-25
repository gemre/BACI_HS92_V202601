from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

from config import build_default_config
from data_loader import load_year_data
from inference import run_yearly_inference
from main import _load_homophily_mapping_df, _load_node_group_map
from network_builder import build_yearly_network

FULL_CONTROL_ATTRS = (
    "continent",
    "income_group",
    "subregion",
    "wto_member",
    "pta_bloc",
    "political_regime_bin",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sectoral decomposition pilot for one year.")
    parser.add_argument("--year", type=int, default=2024, help="Year to analyze.")
    parser.add_argument("--n-sims", type=int, default=20, help="Monte Carlo simulations per sector/model.")
    parser.add_argument("--top-sectors", type=int, default=8, help="Number of HS2 sectors to evaluate.")
    parser.add_argument(
        "--min-edges",
        type=int,
        default=40,
        help="Skip sector-model runs when observed graph has fewer edges than this.",
    )
    parser.add_argument(
        "--swap-multiplier",
        type=int,
        default=1,
        help="edge_swap_multiplier for faster or stricter randomization.",
    )
    parser.add_argument(
        "--swap-max-tries-multiplier",
        type=int,
        default=2,
        help="edge_swap_max_tries_multiplier for faster or stricter randomization.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="analysis2",
        help="Optional suffix tag for output filename.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing file instead of resuming.")
    return parser.parse_args()


def _load_hs2_labels(root_dir: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    code_file = root_dir.parent / "product_codes_HS92_V202601.csv"
    if not code_file.exists():
        return labels

    product_df = pd.read_csv(code_file, dtype={"code": str})
    product_df["code"] = product_df["code"].astype(str).str.zfill(6)
    product_df["hs2"] = product_df["code"].str[:2]

    for hs2, group in product_df.groupby("hs2", as_index=False):
        descriptions = group["description"].dropna().astype(str)
        if descriptions.empty:
            labels[str(hs2)] = f"HS2 {hs2}"
            continue
        first_desc = descriptions.iloc[0].strip()
        short_label = first_desc.split(":")[0].strip() or first_desc
        labels[str(hs2)] = short_label

    return labels


def _select_top_hs2(year_df: pd.DataFrame, top_n: int) -> list[str]:
    temp = year_df.copy()
    temp["hs2"] = temp["hs6"].astype(str).str.zfill(6).str[:2]
    ranked = (
        temp.groupby("hs2", as_index=False)["trade_value"]
        .sum()
        .sort_values("trade_value", ascending=False)
        .head(top_n)
    )
    return [str(x).zfill(2) for x in ranked["hs2"].tolist()]


def _make_results_path(project_root: Path, year: int, n_sims: int, tag: str) -> Path:
    tag_suffix = f"_{tag}" if tag else ""
    return (
        project_root
        / "outputs"
        / "results"
        / f"analysis2_sectoral_decomposition_pilot_{year}_{n_sims}sims{tag_suffix}.csv"
    )


def _run_model_for_sector(
    year: int,
    sector_graph,
    sector_code: str,
    sector_label: str,
    model_name: str,
    null_method: str,
    null_attrs: tuple[str, ...],
    base_config,
    n_sims: int,
    swap_multiplier: int,
    swap_max_tries_multiplier: int,
    full_mapping_df: pd.DataFrame | None,
) -> dict:
    model_config = replace(
        base_config,
        null_model=replace(
            base_config.null_model,
            method=null_method,
            n_simulations=n_sims,
            edge_swap_multiplier=swap_multiplier,
            edge_swap_max_tries_multiplier=swap_max_tries_multiplier,
            homophily_attribute=(null_attrs[0] if null_attrs else base_config.null_model.homophily_attribute),
            homophily_attributes=null_attrs,
        ),
    )

    node_group_map = None
    if null_method == "edge_swap_homophily":
        node_group_map = _load_node_group_map(model_config, full_mapping_df, year)

    inference_result = run_yearly_inference(
        year=year,
        observed_graph=sector_graph,
        null_model=model_config.null_model,
        node_group_map=node_group_map,
    )

    row = dict(inference_result.summary)
    row["model"] = model_name
    row["hs2"] = sector_code
    row["sector_label"] = sector_label
    row["n_controls"] = len(null_attrs)
    row["controls"] = " | ".join(null_attrs)
    row["transitivity_gap"] = row["observed_transitivity"] - row["null_mean_transitivity"]
    row["triangles_gap"] = row["observed_triangles"] - row["null_mean_triangles"]
    row["observed_nodes"] = int(sector_graph.number_of_nodes())
    row["observed_edges"] = int(sector_graph.number_of_edges())
    return row


def main() -> None:
    args = parse_args()
    year = int(args.year)

    project_root = Path(__file__).resolve().parent
    results_file = _make_results_path(project_root, year, int(args.n_sims), str(args.tag))
    results_file.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    done_keys: set[tuple[str, str]] = set()
    if results_file.exists() and not args.overwrite:
        try:
            existing_df = pd.read_csv(results_file)
            if not existing_df.empty and {"hs2", "model"}.issubset(existing_df.columns):
                rows = existing_df.to_dict(orient="records")
                done_keys = {
                    (str(r.get("hs2", "")), str(r.get("model", "")))
                    for r in rows
                    if r.get("hs2") is not None and r.get("model") is not None
                }
                print(f"Resuming from {results_file} with {len(done_keys)} completed sector-model rows")
        except Exception as exc:
            print(f"Could not parse existing file ({exc}). Starting fresh.")

    base_config = build_default_config(project_root)
    base_config = replace(
        base_config,
        years=(year,),
        robustness_specifications=tuple(),
        build_dyadic_panel=False,
        save_simulation_draws=False,
        save_yearly_adjacency_csv=False,
    )

    year_data = load_year_data(year=year, config=base_config, preloaded_data=None)
    if year_data.empty:
        raise RuntimeError(f"No data available for year {year} after filtering.")

    year_data = year_data.copy()
    year_data["hs2"] = year_data["hs6"].astype(str).str.zfill(6).str[:2]

    top_hs2 = _select_top_hs2(year_data, top_n=int(args.top_sectors))
    hs2_labels = _load_hs2_labels(project_root)

    full_controls_config = replace(
        base_config,
        null_model=replace(
            base_config.null_model,
            method="edge_swap_homophily",
            homophily_attribute=FULL_CONTROL_ATTRS[0],
            homophily_attributes=FULL_CONTROL_ATTRS,
        ),
    )
    full_mapping_df = _load_homophily_mapping_df(full_controls_config)

    print(f"Top HS2 sectors for {year}: {', '.join(top_hs2)}")

    models = [
        ("degree_only", "edge_swap", tuple()),
        ("full_controls", "edge_swap_homophily", FULL_CONTROL_ATTRS),
    ]

    start = time.time()
    for hs2 in top_hs2:
        sector_df = year_data.loc[year_data["hs2"] == hs2].copy()
        sector_label = hs2_labels.get(hs2, f"HS2 {hs2}")

        sector_network = build_yearly_network(year_data=sector_df, year=year, config=base_config)
        observed_edges = int(sector_network.graph.number_of_edges())
        observed_nodes = int(sector_network.graph.number_of_nodes())
        total_trade = float(sector_network.weighted_edges["weight"].sum()) if not sector_network.weighted_edges.empty else 0.0

        if observed_edges < int(args.min_edges):
            print(
                f"Skipping HS2 {hs2} ({sector_label}): only {observed_edges} edges (< {int(args.min_edges)})."
            )
            continue

        print(
            f"Running HS2 {hs2} ({sector_label}) with {observed_nodes} nodes, {observed_edges} edges, trade={total_trade:,.0f}"
        )

        for model_name, method, attrs in models:
            key = (hs2, model_name)
            if key in done_keys:
                print(f"  {model_name}: already completed, skipping")
                continue

            row = _run_model_for_sector(
                year=year,
                sector_graph=sector_network.graph,
                sector_code=hs2,
                sector_label=sector_label,
                model_name=model_name,
                null_method=method,
                null_attrs=attrs,
                base_config=base_config,
                n_sims=int(args.n_sims),
                swap_multiplier=int(args.swap_multiplier),
                swap_max_tries_multiplier=int(args.swap_max_tries_multiplier),
                full_mapping_df=full_mapping_df,
            )
            row["total_trade_weight"] = total_trade
            rows.append(row)
            done_keys.add(key)

            checkpoint_df = pd.DataFrame(rows).sort_values(["hs2", "model"]).reset_index(drop=True)
            checkpoint_df.to_csv(results_file, index=False)
            print(
                f"  {model_name}: trans_gap={row['transitivity_gap']:.6f}, tri_gap={row['triangles_gap']:.1f}, "
                f"p_trans={row['transitivity_p_value_one_sided']:.3f}, p_tri={row['triangles_p_value_one_sided']:.3f}"
            )

    out_df = pd.DataFrame(rows).sort_values(["hs2", "model"]).reset_index(drop=True)
    out_df.to_csv(results_file, index=False)

    print(f"Saved pilot sectoral decomposition to {results_file}")
    print(f"Rows: {len(out_df)}")
    print(f"Runtime: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
