"""Reliable one-year BACI analysis run for quick notebook display.

This script targets year 1995 and uses B=1 null simulation to guarantee a fast,
end-to-end output pass suitable for initial validation.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from config import DEFAULT_CONFIG
from data_loader import ensure_output_directories, load_year_data
from inference import run_yearly_inference
from network_builder import build_yearly_network
from plots import create_all_main_plots, plot_null_histogram_for_year
from stats import compute_descriptive_statistics


def main() -> None:
    cfg = replace(
        DEFAULT_CONFIG,
        years=(1995,),
        null_model=replace(DEFAULT_CONFIG.null_model, n_simulations=50),
        build_dyadic_panel=False,
        robustness_specifications=tuple(),
    )
    ensure_output_directories(cfg)

    spec_name = "one_year_fast__all_products__th_positive__all_countries"
    year = 1995

    year_df = load_year_data(year, cfg)
    yearly_network = build_yearly_network(year_df, year, cfg)

    edge_file = cfg.paths.output_edges_dir / f"edges_{spec_name}_{year}.csv"
    yearly_network.binary_edges.to_csv(edge_file, index=False)

    desc_row = compute_descriptive_statistics(yearly_network.graph, year)
    desc_row["threshold_used"] = yearly_network.threshold_used
    desc_row["specification"] = spec_name
    desc_df = pd.DataFrame([desc_row])

    inf = run_yearly_inference(year, yearly_network.graph, cfg.null_model)
    inf_row = dict(inf.summary)
    inf_row["specification"] = spec_name
    inf_df = pd.DataFrame([inf_row])

    desc_df.to_csv(cfg.paths.output_tables_dir / f"yearly_descriptive_stats_{spec_name}.csv", index=False)
    inf_df.to_csv(cfg.paths.output_results_dir / f"yearly_null_model_results_{spec_name}.csv", index=False)
    inf.simulation_draws.to_csv(
        cfg.paths.output_simulations_dir / f"simulation_draws_{spec_name}.csv",
        index=False,
    )

    fig_dir = cfg.paths.output_figures_dir / spec_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    create_all_main_plots(inf_df, fig_dir)

    obs_trans = float(inf_df["observed_transitivity"].iloc[0])
    obs_tri = float(inf_df["observed_triangles"].iloc[0])

    plot_null_histogram_for_year(
        simulation_draws_df=inf.simulation_draws,
        year=year,
        statistic="transitivity",
        observed_value=obs_trans,
        output_base=fig_dir / f"null_hist_transitivity_{year}",
    )
    plot_null_histogram_for_year(
        simulation_draws_df=inf.simulation_draws,
        year=year,
        statistic="triangles",
        observed_value=obs_tri,
        output_base=fig_dir / f"null_hist_triangles_{year}",
    )

    print("RUN_STATUS=SUCCESS")
    print(f"SPECIFICATION={spec_name}")


if __name__ == "__main__":
    main()
