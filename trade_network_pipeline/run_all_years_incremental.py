"""Run BACI analysis for all available yearly files with incremental saves.

This script is designed for long jobs:
- detects all available years from BACI yearly filenames
- processes one year at a time
- writes cumulative result tables after each year
"""

from __future__ import annotations

import gc
import re
import traceback
from dataclasses import replace
from pathlib import Path

import pandas as pd

from config import DEFAULT_CONFIG
from data_loader import ensure_output_directories, load_year_data
from inference import run_yearly_inference
from network_builder import build_yearly_network
from plots import create_all_main_plots, plot_null_histogram_for_year
from stats import compute_descriptive_statistics


def detect_available_years(data_dir: Path) -> tuple[int, ...]:
    """Detect BACI years from files like BACI_HS92_Y1995_V202601.csv."""
    years: list[int] = []
    pattern = re.compile(r"BACI_HS92_Y(\d{4})_V\d+\.csv$")

    for file_path in data_dir.glob("BACI_HS92_Y*_V*.csv"):
        match = pattern.search(file_path.name)
        if match:
            years.append(int(match.group(1)))

    return tuple(sorted(set(years)))


def main() -> None:
    available_years = detect_available_years(DEFAULT_CONFIG.paths.data_dir)
    if not available_years:
        raise FileNotFoundError("No yearly BACI files found in configured data directory.")

    cfg = replace(
        DEFAULT_CONFIG,
        years=available_years,
        null_model=replace(DEFAULT_CONFIG.null_model, n_simulations=1, method="configuration"),
        build_dyadic_panel=False,
        robustness_specifications=tuple(),
    )

    ensure_output_directories(cfg)

    spec_name = "zz_notebook_all_years__all_products__th_positive__all_countries"

    descriptive_rows: list[dict] = []
    inference_rows: list[dict] = []
    simulation_rows: list[pd.DataFrame] = []

    descriptive_file = cfg.paths.output_tables_dir / f"yearly_descriptive_stats_{spec_name}.csv"
    inference_file = cfg.paths.output_results_dir / f"yearly_null_model_results_{spec_name}.csv"
    simulation_file = cfg.paths.output_simulations_dir / f"simulation_draws_{spec_name}.csv"

    for year in cfg.years:
        print(f"[INFO] Processing year {year}")
        try:
            year_df = load_year_data(year, cfg)
            if year_df.empty:
                print(f"[WARN] No records after filtering for year {year}, skipping.")
                continue

            yearly_network = build_yearly_network(year_df, year, cfg)

            edge_file = cfg.paths.output_edges_dir / f"edges_{spec_name}_{year}.csv"
            yearly_network.binary_edges.to_csv(edge_file, index=False)

            desc_row = compute_descriptive_statistics(yearly_network.graph, year)
            desc_row["threshold_used"] = yearly_network.threshold_used
            desc_row["specification"] = spec_name
            descriptive_rows.append(desc_row)

            year_inference = run_yearly_inference(year, yearly_network.graph, cfg.null_model)
            inf_row = dict(year_inference.summary)
            inf_row["specification"] = spec_name
            inference_rows.append(inf_row)

            draws_df = year_inference.simulation_draws.copy()
            draws_df["specification"] = spec_name
            simulation_rows.append(draws_df)

            # Incremental persistence after each completed year.
            pd.DataFrame(descriptive_rows).sort_values("year").to_csv(descriptive_file, index=False)
            pd.DataFrame(inference_rows).sort_values("year").to_csv(inference_file, index=False)
            pd.concat(simulation_rows, axis=0, ignore_index=True).to_csv(simulation_file, index=False)

            print(f"[INFO] Saved cumulative outputs through year {year}")
        except Exception as exc:
            print(f"[ERROR] Failed year {year}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
        finally:
            gc.collect()

    if not inference_rows:
        print("[WARN] No yearly inference rows generated.")
        return

    inference_df = pd.DataFrame(inference_rows).sort_values("year").reset_index(drop=True)
    figure_dir = cfg.paths.output_figures_dir / spec_name
    figure_dir.mkdir(parents=True, exist_ok=True)

    create_all_main_plots(inference_df, figure_dir)

    selected_year = int(inference_df["year"].max())
    selected_row = inference_df.loc[inference_df["year"] == selected_year].iloc[0]

    all_draws = pd.concat(simulation_rows, axis=0, ignore_index=True)
    plot_null_histogram_for_year(
        simulation_draws_df=all_draws,
        year=selected_year,
        statistic="transitivity",
        observed_value=float(selected_row["observed_transitivity"]),
        output_base=figure_dir / f"null_hist_transitivity_{selected_year}",
    )
    plot_null_histogram_for_year(
        simulation_draws_df=all_draws,
        year=selected_year,
        statistic="triangles",
        observed_value=float(selected_row["observed_triangles"]),
        output_base=figure_dir / f"null_hist_triangles_{selected_year}",
    )

    print("[INFO] All-years run complete.")
    print(f"[INFO] Years processed: {len(inference_rows)}")


if __name__ == "__main__":
    main()
