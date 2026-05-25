"""Quick test: 2024 with 100 simulations to gauge timing."""

import time
from dataclasses import replace
from pathlib import Path

from config import DEFAULT_CONFIG
from data_loader import ensure_output_directories, load_year_data
from inference import run_yearly_inference
from network_builder import build_yearly_network
from stats import compute_descriptive_statistics
import pandas as pd


def main():
    year = 2024
    print(f"[INFO] Testing year {year} with 100 simulations...")
    start_total = time.time()

    # Configure for 100 simulations
    cfg = replace(
        DEFAULT_CONFIG,
        years=(year,),
        null_model=replace(
            DEFAULT_CONFIG.null_model, 
            n_simulations=100, 
            method="configuration"
        ),
        build_dyadic_panel=False,
        robustness_specifications=tuple(),
    )

    ensure_output_directories(cfg)
    spec_name = "zz_test_100_sims"

    # Load and process
    start_load = time.time()
    year_df = load_year_data(year, cfg)
    load_time = time.time() - start_load
    print(f"[INFO] Data loading took {load_time:.2f}s")

    if year_df.empty:
        print(f"[WARN] No records for year {year}")
        return

    # Build network
    start_network = time.time()
    yearly_network = build_yearly_network(year_df, year, cfg)
    network_time = time.time() - start_network
    print(f"[INFO] Network building took {network_time:.2f}s")
    print(f"       Nodes: {yearly_network.graph.number_of_nodes()}, Edges: {yearly_network.graph.number_of_edges()}")

    # Run inference (main simulation step)
    start_inference = time.time()
    year_inference = run_yearly_inference(year, yearly_network.graph, cfg.null_model)
    inference_time = time.time() - start_inference
    print(f"[INFO] Inference (100 sims) took {inference_time:.2f}s")

    # Save results
    pd.DataFrame([year_inference.summary]).to_csv(
        cfg.paths.output_results_dir / f"yearly_null_model_results_{spec_name}.csv",
        index=False
    )

    total_time = time.time() - start_total
    print(f"\n[RESULT] Total time for 1 year with 100 simulations: {total_time:.2f}s")
    print(f"[RESULT] Estimated time for 30 years: {total_time * 30:.1f}s = {total_time * 30 / 60:.1f} minutes")

    # Show results
    print(f"\n[SUMMARY]")
    print(f"  Observed triangles: {year_inference.summary['observed_triangles']:.0f}")
    print(f"  Null mean triangles: {year_inference.summary['null_mean_triangles']:.0f}")
    print(f"  Triangles z-score: {year_inference.summary['triangles_z_score']:.3f}")
    print(f"  Triangles p-value: {year_inference.summary['triangles_p_value_one_sided']:.4f}")
    print(f"\n  Observed transitivity: {year_inference.summary['observed_transitivity']:.4f}")
    print(f"  Null mean transitivity: {year_inference.summary['null_mean_transitivity']:.4f}")
    print(f"  Transitivity z-score: {year_inference.summary['transitivity_z_score']:.3f}")
    print(f"  Transitivity p-value: {year_inference.summary['transitivity_p_value_one_sided']:.4f}")


if __name__ == "__main__":
    main()
