"""Build full-sample plots from cumulative all-years result files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import DEFAULT_CONFIG
from plots import create_all_main_plots, plot_null_histogram_for_year


SPEC_NAME = "zz_notebook_all_years__all_products__th_positive__all_countries"


def main() -> None:
    results_file = (
        DEFAULT_CONFIG.paths.output_results_dir
        / f"yearly_null_model_results_{SPEC_NAME}.csv"
    )
    sims_file = (
        DEFAULT_CONFIG.paths.output_simulations_dir
        / f"simulation_draws_{SPEC_NAME}.csv"
    )

    if not results_file.exists():
        raise FileNotFoundError(f"Missing results file: {results_file}")

    results_df = pd.read_csv(results_file).sort_values("year").reset_index(drop=True)

    figure_dir = DEFAULT_CONFIG.paths.output_figures_dir / SPEC_NAME
    figure_dir.mkdir(parents=True, exist_ok=True)

    create_all_main_plots(results_df, figure_dir)

    if sims_file.exists() and not results_df.empty:
        draws_df = pd.read_csv(sims_file)
        selected_year = int(results_df["year"].max())
        selected_row = results_df.loc[results_df["year"] == selected_year].iloc[0]

        plot_null_histogram_for_year(
            simulation_draws_df=draws_df,
            year=selected_year,
            statistic="transitivity",
            observed_value=float(selected_row["observed_transitivity"]),
            output_base=figure_dir / f"null_hist_transitivity_{selected_year}",
        )
        plot_null_histogram_for_year(
            simulation_draws_df=draws_df,
            year=selected_year,
            statistic="triangles",
            observed_value=float(selected_row["observed_triangles"]),
            output_base=figure_dir / f"null_hist_triangles_{selected_year}",
        )

    print("[INFO] Full-sample plots built")


if __name__ == "__main__":
    main()
