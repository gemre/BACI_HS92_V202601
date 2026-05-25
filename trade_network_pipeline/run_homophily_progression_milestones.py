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

HOMOPHILY_STAGES = [
    ("baseline_3layer", ("continent", "income_group", "subregion")),
    ("plus_wto", ("continent", "income_group", "subregion", "wto_member")),
    ("plus_wto_pta", ("continent", "income_group", "subregion", "wto_member", "pta_bloc")),
    ("plus_wto_regime", ("continent", "income_group", "subregion", "wto_member", "political_regime_bin")),
    ("full_controls", ("continent", "income_group", "subregion", "wto_member", "pta_bloc", "political_regime_bin")),
]
STAGE_YEARS = (1995, 2001, 2010, 2024)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run staged homophily progression on milestone years.")
    parser.add_argument("--n-sims", type=int, default=30, help="Monte Carlo simulations per year/stage.")
    parser.add_argument(
        "--years",
        type=int,
        nargs="*",
        default=list(STAGE_YEARS),
        help="Milestone years to run (space-separated).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="",
        help="Optional suffix tag for output filename, e.g., quicktest.",
    )
    parser.add_argument(
        "--swap-multiplier",
        type=int,
        default=2,
        help="edge_swap_multiplier for faster or stricter randomization.",
    )
    parser.add_argument(
        "--swap-max-tries-multiplier",
        type=int,
        default=6,
        help="edge_swap_max_tries_multiplier for faster or stricter randomization.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output file instead of resuming from it.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stage_years = tuple(int(y) for y in args.years)
    n_sims = int(args.n_sims)

    project_root = Path(__file__).resolve().parent
    tag_suffix = f"_{args.tag}" if args.tag else ""
    results_file = project_root / "outputs" / "results" / f"analysis2_homophily_progression_milestone_years_{n_sims}sims{tag_suffix}.csv"
    results_file.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    done_pairs: set[tuple[str, int]] = set()
    if results_file.exists() and not args.overwrite:
        try:
            existing_df = pd.read_csv(results_file)
            if not existing_df.empty and {"stage", "year"}.issubset(existing_df.columns):
                rows = existing_df.to_dict(orient="records")
                done_pairs = {
                    (str(r.get("stage", "")), int(r.get("year", -1)))
                    for r in rows
                    if r.get("stage") is not None and r.get("year") is not None
                }
                print(f"Resuming from existing file with {len(done_pairs)} completed stage-year rows: {results_file}")
        except Exception as exc:
            print(f"Could not read existing results file for resume ({exc}). Starting fresh.")

    stage_base_config = build_default_config(project_root)
    stage_base_config = replace(
        stage_base_config,
        years=stage_years,
        robustness_specifications=tuple(),
        build_dyadic_panel=False,
        save_simulation_draws=False,
        save_yearly_adjacency_csv=False,
    )
    stage_base_config = replace(
        stage_base_config,
        null_model=replace(
            stage_base_config.null_model,
            n_simulations=n_sims,
            edge_swap_multiplier=int(args.swap_multiplier),
            edge_swap_max_tries_multiplier=int(args.swap_max_tries_multiplier),
        ),
    )

    yearly_network_cache = {}
    load_start = time.time()
    for year in stage_base_config.years:
        year_data = load_year_data(year=year, config=stage_base_config, preloaded_data=None)
        if year_data.empty:
            continue
        yearly_network_cache[int(year)] = build_yearly_network(year_data=year_data, year=year, config=stage_base_config)
        print(f"Prepared observed network for {year}")

    print(f"Prepared {len(yearly_network_cache)} yearly observed networks in {time.time() - load_start:.1f}s")

    run_start = time.time()
    for stage_name, attrs in HOMOPHILY_STAGES:
        stage_config = replace(
            stage_base_config,
            null_model=replace(
                stage_base_config.null_model,
                homophily_attribute=attrs[0],
                homophily_attributes=attrs,
            ),
        )
        mapping_df = _load_homophily_mapping_df(stage_config)
        print(f"Running {stage_name} with {len(attrs)} controls: {attrs}")

        for year in sorted(yearly_network_cache):
            if (stage_name, int(year)) in done_pairs:
                print(f"  {year}: already completed in prior run, skipping")
                continue

            yearly_network = yearly_network_cache[year]
            node_group_map = _load_node_group_map(stage_config, mapping_df, year)
            inference_result = run_yearly_inference(
                year=year,
                observed_graph=yearly_network.graph,
                null_model=stage_config.null_model,
                node_group_map=node_group_map,
            )
            row = dict(inference_result.summary)
            row["stage"] = stage_name
            row["n_controls"] = len(attrs)
            row["controls"] = " | ".join(attrs)
            row["transitivity_gap"] = row["observed_transitivity"] - row["null_mean_transitivity"]
            row["triangles_gap"] = row["observed_triangles"] - row["null_mean_triangles"]
            rows.append(row)
            done_pairs.add((stage_name, int(year)))

            checkpoint_df = pd.DataFrame(rows).sort_values(["stage", "year"]).reset_index(drop=True)
            checkpoint_df.to_csv(results_file, index=False)
            print(
                f"  {year}: trans gap={row['transitivity_gap']:.6f}, tri gap={row['triangles_gap']:.1f}, "
                f"p_trans={row['transitivity_p_value_one_sided']:.3f}, p_tri={row['triangles_p_value_one_sided']:.3f}"
            )

    results_df = pd.DataFrame(rows).sort_values(["stage", "year"]).reset_index(drop=True)
    results_df.to_csv(results_file, index=False)

    print(f"Saved staged homophily results to {results_file}")
    print(f"Total rows: {len(results_df)}")
    print(f"Total runtime: {time.time() - run_start:.1f}s")


if __name__ == "__main__":
    main()
