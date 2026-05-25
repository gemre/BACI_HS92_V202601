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
    parser = argparse.ArgumentParser(description="Run multi-year sectoral panel with degree-only vs full-controls nulls.")
    parser.add_argument("--years", type=int, nargs="+", default=[1995, 2005, 2015, 2024])
    parser.add_argument("--hs2", type=str, nargs="+", default=["27", "30", "71", "84", "85", "87"])
    parser.add_argument("--n-sims", type=int, default=8)
    parser.add_argument("--min-edges", type=int, default=20)
    parser.add_argument("--swap-multiplier", type=int, default=1)
    parser.add_argument("--swap-max-tries-multiplier", type=int, default=2)
    parser.add_argument("--tag", type=str, default="analysis2_panel4y")
    parser.add_argument("--overwrite", action="store_true")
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


def _results_path(project_root: Path, years: list[int], n_sims: int, tag: str) -> Path:
    year_tag = f"{min(years)}_{max(years)}"
    tag_suffix = f"_{tag}" if tag else ""
    return project_root / "outputs" / "results" / f"analysis2_sectoral_panel_{year_tag}_{n_sims}sims{tag_suffix}.csv"


def main() -> None:
    args = parse_args()
    years = sorted(set(int(y) for y in args.years))
    hs2_list = [str(x).zfill(2) for x in args.hs2]

    project_root = Path(__file__).resolve().parent
    results_file = _results_path(project_root, years, int(args.n_sims), str(args.tag))
    results_file.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    done_keys: set[tuple[int, str, str]] = set()
    if results_file.exists() and not args.overwrite:
        try:
            existing_df = pd.read_csv(results_file)
            if not existing_df.empty and {"year", "hs2", "model"}.issubset(existing_df.columns):
                rows = existing_df.to_dict(orient="records")
                done_keys = {
                    (int(r.get("year", -1)), str(r.get("hs2", "")), str(r.get("model", "")))
                    for r in rows
                    if r.get("year") is not None and r.get("hs2") is not None and r.get("model") is not None
                }
                print(f"Resuming from {results_file} with {len(done_keys)} completed year-sector-model rows")
        except Exception as exc:
            print(f"Could not parse existing file ({exc}). Starting fresh.")

    base_config = build_default_config(project_root)
    base_config = replace(
        base_config,
        robustness_specifications=tuple(),
        build_dyadic_panel=False,
        save_simulation_draws=False,
        save_yearly_adjacency_csv=False,
    )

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
    hs2_labels = _load_hs2_labels(project_root)

    models = [
        ("degree_only", "edge_swap", tuple()),
        ("full_controls", "edge_swap_homophily", FULL_CONTROL_ATTRS),
    ]

    start = time.time()
    for year in years:
        year_data = load_year_data(year=year, config=base_config, preloaded_data=None)
        if year_data.empty:
            print(f"Skipping year {year}: no data after filtering")
            continue

        year_data = year_data.copy()
        year_data["hs2"] = year_data["hs6"].astype(str).str.zfill(6).str[:2]

        print(f"Year {year}: processing HS2 sectors {', '.join(hs2_list)}")
        for hs2 in hs2_list:
            sector_df = year_data.loc[year_data["hs2"] == hs2].copy()
            sector_label = hs2_labels.get(hs2, f"HS2 {hs2}")

            if sector_df.empty:
                continue

            sector_network = build_yearly_network(year_data=sector_df, year=year, config=base_config)
            observed_edges = int(sector_network.graph.number_of_edges())
            observed_nodes = int(sector_network.graph.number_of_nodes())
            total_trade = (
                float(sector_network.weighted_edges["weight"].sum())
                if not sector_network.weighted_edges.empty
                else 0.0
            )

            if observed_edges < int(args.min_edges):
                print(f"  HS2 {hs2} ({sector_label}): {observed_edges} edges (< {int(args.min_edges)}), skipping")
                continue

            for model_name, method, attrs in models:
                key = (year, hs2, model_name)
                if key in done_keys:
                    continue

                model_config = replace(
                    base_config,
                    null_model=replace(
                        base_config.null_model,
                        method=method,
                        n_simulations=int(args.n_sims),
                        edge_swap_multiplier=int(args.swap_multiplier),
                        edge_swap_max_tries_multiplier=int(args.swap_max_tries_multiplier),
                        homophily_attribute=(attrs[0] if attrs else base_config.null_model.homophily_attribute),
                        homophily_attributes=attrs,
                    ),
                )

                node_group_map = None
                if method == "edge_swap_homophily":
                    node_group_map = _load_node_group_map(model_config, full_mapping_df, year)

                inference_result = run_yearly_inference(
                    year=year,
                    observed_graph=sector_network.graph,
                    null_model=model_config.null_model,
                    node_group_map=node_group_map,
                )

                row = dict(inference_result.summary)
                row["model"] = model_name
                row["hs2"] = hs2
                row["sector_label"] = sector_label
                row["n_controls"] = len(attrs)
                row["controls"] = " | ".join(attrs)
                row["transitivity_gap"] = row["observed_transitivity"] - row["null_mean_transitivity"]
                row["triangles_gap"] = row["observed_triangles"] - row["null_mean_triangles"]
                row["observed_nodes"] = observed_nodes
                row["observed_edges"] = observed_edges
                row["total_trade_weight"] = total_trade
                rows.append(row)
                done_keys.add(key)

                checkpoint_df = pd.DataFrame(rows).sort_values(["year", "hs2", "model"]).reset_index(drop=True)
                checkpoint_df.to_csv(results_file, index=False)
                print(
                    f"  {year} HS2 {hs2} {model_name}: trans_gap={row['transitivity_gap']:.6f}, "
                    f"p_trans={row['transitivity_p_value_one_sided']:.3f}"
                )

    out_df = pd.DataFrame(rows).sort_values(["year", "hs2", "model"]).reset_index(drop=True)
    out_df.to_csv(results_file, index=False)

    print(f"Saved multiyear sectoral panel: {results_file}")
    print(f"Rows: {len(out_df)}")
    print(f"Runtime: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
