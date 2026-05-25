from __future__ import annotations

import traceback
from dataclasses import replace
from pathlib import Path

from config import DEFAULT_CONFIG
from data_loader import load_year_data, ensure_output_directories
from inference import run_yearly_inference
from network_builder import build_yearly_network
from stats import compute_descriptive_statistics


def main() -> None:
    cfg = replace(
        DEFAULT_CONFIG,
        years=(1995,),
        null_model=replace(DEFAULT_CONFIG.null_model, n_simulations=1),
        build_dyadic_panel=False,
        robustness_specifications=tuple(),
    )

    ensure_output_directories(cfg)
    print("STEP 1: config ready")

    try:
        df = load_year_data(1995, cfg)
        print("STEP 2: loaded", df.shape)

        net = build_yearly_network(df, 1995, cfg)
        print(
            "STEP 3: network built",
            "nodes=",
            net.graph.number_of_nodes(),
            "edges=",
            net.graph.number_of_edges(),
        )

        edge_file = cfg.paths.output_edges_dir / "diag_edges_1995.csv"
        net.binary_edges.to_csv(edge_file, index=False)
        print("STEP 4: saved edges", edge_file)

        desc = compute_descriptive_statistics(net.graph, 1995)
        print("STEP 5: desc", desc["n_nodes"], desc["n_edges"], desc["transitivity"])

        inf = run_yearly_inference(1995, net.graph, cfg.null_model)
        print("STEP 6: inference done", inf.summary["transitivity_p_value_one_sided"])

        out_file = cfg.paths.output_results_dir / "diag_inference_1995.csv"
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        import pandas as pd
        pd.DataFrame([inf.summary]).to_csv(out_file, index=False)
        print("STEP 7: saved inference", out_file)

        print("DIAG_STATUS=SUCCESS")
    except Exception as exc:
        print("DIAG_STATUS=FAILED", type(exc).__name__, str(exc))
        traceback.print_exc()


if __name__ == "__main__":
    main()
