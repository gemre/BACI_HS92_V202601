"""Main pipeline runner for BACI trade-network spillover analysis."""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

from config import DEFAULT_CONFIG, PipelineConfig, clone_config_with_overrides, specification_name
from data_loader import ensure_output_directories, load_single_file_data, load_year_data
from dyadic_panel import build_dyadic_panel
from inference import run_yearly_inference
from network_builder import build_yearly_network
from plots import create_all_main_plots, plot_null_histogram_for_year
from stats import compute_descriptive_statistics


LOGGER = logging.getLogger(__name__)


def _selected_homophily_attributes(config: PipelineConfig) -> tuple[str, ...]:
    """Return active homophily attributes (supports backward compatibility)."""
    attrs = tuple(str(a) for a in config.null_model.homophily_attributes if str(a))
    if attrs:
        return attrs
    return (str(config.null_model.homophily_attribute),)


def _load_homophily_mapping_df(config: PipelineConfig) -> pd.DataFrame | None:
    """Load the controls table used for homophily-aware nulls."""
    if config.null_model.method != "edge_swap_homophily":
        return None

    controls_file = config.null_model.homophily_controls_file
    mapping_file = (
        controls_file
        if controls_file is not None and controls_file.exists()
        else config.null_model.homophily_country_codes_file
    )
    if mapping_file is None or not mapping_file.exists():
        LOGGER.warning(
            "Homophily null requested but mapping file is missing: %s. Falling back to UNKNOWN group.",
            mapping_file,
        )
        return None

    try:
        mapping_df = pd.read_csv(mapping_file)
    except Exception as exc:
        LOGGER.warning(
            "Could not read homophily mapping file %s (%s). Falling back to UNKNOWN group.",
            mapping_file,
            exc,
        )
        return None

    return mapping_df


def _load_node_group_map(
    config: PipelineConfig,
    mapping_df: pd.DataFrame | None,
    year: int,
) -> dict[int, str] | None:
    """Load year-appropriate country-code -> group mapping for homophily-aware nulls."""
    if config.null_model.method != "edge_swap_homophily":
        return None
    if mapping_df is None:
        return {}

    attrs = _selected_homophily_attributes(config)
    code_col = str(config.null_model.homophily_country_code_column)
    year_col = str(config.null_model.homophily_year_column)
    required_cols = {code_col, *attrs}
    if not required_cols.issubset(set(mapping_df.columns)):
        LOGGER.warning(
            "Homophily mapping file is missing required columns %s. Falling back to UNKNOWN group.",
            sorted(required_cols),
        )
        return {}

    cleaned = mapping_df.copy()
    if year_col in cleaned.columns:
        year_values = pd.to_numeric(cleaned[year_col], errors="coerce")
        cleaned = cleaned.loc[year_values == year].copy()
        if cleaned.empty:
            LOGGER.warning(
                "Homophily mapping file has no rows for year %s. Falling back to UNKNOWN group.",
                year,
            )
            return {}

    cleaned = cleaned[[code_col, *attrs]].copy()
    cleaned[code_col] = pd.to_numeric(cleaned[code_col], errors="coerce")
    cleaned = cleaned.dropna(subset=[code_col])
    cleaned[code_col] = cleaned[code_col].astype(int)
    cleaned = cleaned.drop_duplicates(subset=[code_col], keep="first")

    for attr in attrs:
        cleaned[attr] = cleaned[attr].fillna(config.null_model.homophily_default_group).astype(str)

    if len(attrs) == 1:
        group_labels = cleaned[attrs[0]].tolist()
    else:
        group_labels = [
            " | ".join(f"{attr}={row[attr]}" for attr in attrs)
            for row in cleaned[list(attrs)].to_dict(orient="records")
        ]

    return dict(
        zip(
            cleaned[code_col].tolist(),
            group_labels,
        )
    )


def configure_logging() -> None:
    """Set up a simple, reproducible logger for the pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _save_year_outputs(
    year: int,
    spec_name: str,
    yearly_network,
    output_edges_dir: Path,
    save_yearly_adjacency_csv: bool,
) -> None:
    """Save yearly edge list (and optionally adjacency matrix)."""
    edge_file = output_edges_dir / f"edges_{spec_name}_{year}.csv"
    yearly_network.binary_edges.to_csv(edge_file, index=False)

    if save_yearly_adjacency_csv:
        adjacency_file = output_edges_dir / f"adjacency_{spec_name}_{year}.csv"
        yearly_network.adjacency_matrix.to_csv(adjacency_file, index=True)


def run_single_specification(config: PipelineConfig, base_name: str) -> None:
    """Run the full yearly workflow for one specification."""
    start_time = time.time()
    spec_name = specification_name(base_name=base_name, config=config)

    LOGGER.info("Starting specification: %s", spec_name)

    preloaded_data = None
    if config.analyze_from_single_file:
        preloaded_data = load_single_file_data(config)

    descriptive_rows: list[dict] = []
    inference_rows: list[dict] = []
    simulation_rows: list[pd.DataFrame] = []
    year_to_graph = {}
    mapping_df = _load_homophily_mapping_df(config)

    for year in config.years:
        LOGGER.info("Processing year %s under %s", year, spec_name)
        node_group_map = _load_node_group_map(config, mapping_df, year)

        year_data = load_year_data(year=year, config=config, preloaded_data=preloaded_data)
        if year_data.empty:
            LOGGER.warning("Skipping year %s because no rows remained after filtering.", year)
            continue

        yearly_network = build_yearly_network(year_data=year_data, year=year, config=config)
        year_to_graph[year] = yearly_network.graph

        _save_year_outputs(
            year=year,
            spec_name=spec_name,
            yearly_network=yearly_network,
            output_edges_dir=config.paths.output_edges_dir,
            save_yearly_adjacency_csv=config.save_yearly_adjacency_csv,
        )

        descriptive = compute_descriptive_statistics(yearly_network.graph, year=year)
        descriptive["threshold_used"] = yearly_network.threshold_used
        descriptive["specification"] = spec_name
        descriptive_rows.append(descriptive)

        yearly_inference = run_yearly_inference(
            year=year,
            observed_graph=yearly_network.graph,
            null_model=config.null_model,
            node_group_map=node_group_map,
        )
        inference_row = dict(yearly_inference.summary)
        inference_row["specification"] = spec_name
        inference_rows.append(inference_row)

        if config.save_simulation_draws:
            draws = yearly_inference.simulation_draws.copy()
            draws["specification"] = spec_name
            simulation_rows.append(draws)

    if not descriptive_rows:
        LOGGER.warning("No valid years processed for %s; no output tables written.", spec_name)
        return

    descriptive_df = pd.DataFrame(descriptive_rows).sort_values("year").reset_index(drop=True)
    inference_df = pd.DataFrame(inference_rows).sort_values("year").reset_index(drop=True)

    descriptive_file = config.paths.output_tables_dir / f"yearly_descriptive_stats_{spec_name}.csv"
    inference_file = config.paths.output_results_dir / f"yearly_null_model_results_{spec_name}.csv"

    descriptive_df.to_csv(descriptive_file, index=False)
    inference_df.to_csv(inference_file, index=False)

    simulation_df = pd.DataFrame()
    if simulation_rows:
        simulation_df = pd.concat(simulation_rows, axis=0, ignore_index=True)
        simulation_file = config.paths.output_simulations_dir / f"simulation_draws_{spec_name}.csv"
        simulation_df.to_csv(simulation_file, index=False)

    figure_dir = config.paths.output_figures_dir / spec_name
    figure_dir.mkdir(parents=True, exist_ok=True)
    create_all_main_plots(inference_df, figure_dir)

    if not simulation_df.empty:
        selected_year = int(inference_df["year"].max())
        obs_trans = float(
            inference_df.loc[inference_df["year"] == selected_year, "observed_transitivity"].iloc[0]
        )
        obs_tri = float(inference_df.loc[inference_df["year"] == selected_year, "observed_triangles"].iloc[0])

        plot_null_histogram_for_year(
            simulation_draws_df=simulation_df,
            year=selected_year,
            statistic="transitivity",
            observed_value=obs_trans,
            output_base=figure_dir / f"null_hist_transitivity_{selected_year}",
        )
        plot_null_histogram_for_year(
            simulation_draws_df=simulation_df,
            year=selected_year,
            statistic="triangles",
            observed_value=obs_tri,
            output_base=figure_dir / f"null_hist_triangles_{selected_year}",
        )

    if config.build_dyadic_panel and year_to_graph:
        dyadic_df = build_dyadic_panel(year_to_graph=year_to_graph, years=list(config.years))
        dyadic_file = config.paths.output_tables_dir / f"dyadic_panel_{spec_name}.csv"
        dyadic_df.to_csv(dyadic_file, index=False)

    elapsed = time.time() - start_time
    LOGGER.info("Completed specification %s in %.2f seconds", spec_name, elapsed)


def run_all_specifications(base_config: PipelineConfig) -> None:
    """Run baseline and robustness specifications."""
    ensure_output_directories(base_config)

    run_single_specification(base_config, base_name="baseline")

    for spec in base_config.robustness_specifications:
        spec_name = str(spec.get("name", "robustness"))
        overrides = {k: v for k, v in spec.items() if k != "name"}
        spec_config = clone_config_with_overrides(base_config, overrides)
        run_single_specification(spec_config, base_name=spec_name)


def main() -> None:
    """Entry point."""
    configure_logging()

    config = DEFAULT_CONFIG

    # Example for ad-hoc edits in thesis experiments:
    # config = replace(config, years=tuple(range(2000, 2025)))
    # config = replace(config, build_dyadic_panel=False)

    run_all_specifications(config)


if __name__ == "__main__":
    main()
