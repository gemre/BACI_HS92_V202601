"""Process one year and append/update cumulative all-years output files."""

from __future__ import annotations

import argparse
from dataclasses import replace

import pandas as pd

from config import DEFAULT_CONFIG
from data_loader import ensure_output_directories, load_year_data
from inference import run_yearly_inference
from network_builder import build_yearly_network
from stats import compute_descriptive_statistics


SPEC_NAME = "zz_notebook_all_years__all_products__th_positive__all_countries"


def upsert_by_year(existing: pd.DataFrame, new_row_df: pd.DataFrame) -> pd.DataFrame:
    if existing.empty:
        return new_row_df.copy()
    merged = pd.concat([existing, new_row_df], ignore_index=True)
    merged = merged.sort_values("year").drop_duplicates(subset=["year"], keep="last")
    return merged.sort_values("year").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, required=True)
    args = parser.parse_args()

    cfg = replace(
        DEFAULT_CONFIG,
        years=(args.year,),
        null_model=replace(DEFAULT_CONFIG.null_model, n_simulations=1, method="configuration"),
        build_dyadic_panel=False,
        robustness_specifications=tuple(),
    )
    ensure_output_directories(cfg)

    year = args.year
    print(f"[INFO] Year {year} start")

    year_df = load_year_data(year, cfg)
    if year_df.empty:
        print(f"[WARN] Year {year} empty after filtering")
        return

    yearly_network = build_yearly_network(year_df, year, cfg)

    edge_file = cfg.paths.output_edges_dir / f"edges_{SPEC_NAME}_{year}.csv"
    yearly_network.binary_edges.to_csv(edge_file, index=False)

    desc_row = compute_descriptive_statistics(yearly_network.graph, year)
    desc_row["threshold_used"] = yearly_network.threshold_used
    desc_row["specification"] = SPEC_NAME
    desc_new = pd.DataFrame([desc_row])

    inf = run_yearly_inference(year, yearly_network.graph, cfg.null_model)
    inf_row = dict(inf.summary)
    inf_row["specification"] = SPEC_NAME
    inf_new = pd.DataFrame([inf_row])

    draws_new = inf.simulation_draws.copy()
    draws_new["specification"] = SPEC_NAME

    descriptive_file = cfg.paths.output_tables_dir / f"yearly_descriptive_stats_{SPEC_NAME}.csv"
    inference_file = cfg.paths.output_results_dir / f"yearly_null_model_results_{SPEC_NAME}.csv"
    simulation_file = cfg.paths.output_simulations_dir / f"simulation_draws_{SPEC_NAME}.csv"

    if descriptive_file.exists():
        desc_existing = pd.read_csv(descriptive_file)
    else:
        desc_existing = pd.DataFrame()

    if inference_file.exists():
        inf_existing = pd.read_csv(inference_file)
    else:
        inf_existing = pd.DataFrame()

    if simulation_file.exists():
        draws_existing = pd.read_csv(simulation_file)
    else:
        draws_existing = pd.DataFrame()

    desc_out = upsert_by_year(desc_existing, desc_new)
    inf_out = upsert_by_year(inf_existing, inf_new)

    if draws_existing.empty:
        draws_out = draws_new.copy()
    else:
        draws_out = pd.concat([draws_existing, draws_new], ignore_index=True)
        draws_out = draws_out.sort_values(["year", "simulation_id"]).drop_duplicates(
            subset=["year", "simulation_id", "specification"],
            keep="last",
        )

    desc_out.to_csv(descriptive_file, index=False)
    inf_out.to_csv(inference_file, index=False)
    draws_out.to_csv(simulation_file, index=False)

    print(f"[INFO] Year {year} done")


if __name__ == "__main__":
    main()
