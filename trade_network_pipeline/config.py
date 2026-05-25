"""Central configuration for yearly BACI trade network analysis.

Project structure
-----------------
trade_network_pipeline/
    config.py
    data_loader.py
    network_builder.py
    stats.py
    null_model.py
    inference.py
    plots.py
    dyadic_panel.py
    main.py
    README.md
    outputs/
        edges/
        tables/
        results/
        simulations/
        figures/

How to run
----------
1) Set paths and options below.
2) From this folder run: python main.py
3) Outputs are written into outputs/ subfolders.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ColumnConfig:
    """Column names in the input BACI-like CSV files."""

    year: str = "year"
    exporter: str = "exporter"
    importer: str = "importer"
    hs6: str = "hs6"
    trade_value: str = "trade_value"


@dataclass(frozen=True)
class ThresholdConfig:
    """Link-definition settings for binary network construction.

    rule options:
    - "positive": D_ij = 1 if W_ij > 0
    - "fixed": D_ij = 1 if W_ij > value
    - "percentile": D_ij = 1 if W_ij >= p-th percentile of W_ij
    """

    rule: str = "positive"
    value: float = 0.0
    percentile: float = 75.0


@dataclass(frozen=True)
class ProductFilterConfig:
    """Product filtering options."""

    enabled: bool = False
    hs6_codes: tuple[str, ...] = tuple()
    hs6_prefixes: tuple[str, ...] = tuple()


@dataclass(frozen=True)
class NullModelConfig:
    """Simulation settings for degree-sequence-conditioned null graphs."""

    n_simulations: int = 500
    method: str = "edge_swap"
    seed: int = 20260403
    edge_swap_multiplier: int = 10
    edge_swap_max_tries_multiplier: int = 20
    homophily_country_codes_file: Path | None = None
    homophily_controls_file: Path | None = None
    homophily_country_code_column: str = "country_code"
    homophily_year_column: str = "year"
    homophily_attribute: str = "continent"
    homophily_attributes: tuple[str, ...] = tuple()
    homophily_default_group: str = "UNKNOWN"


@dataclass(frozen=True)
class PathsConfig:
    """Input and output paths."""

    root_dir: Path
    data_dir: Path
    single_file_path: Path | None
    yearly_file_template: str
    outputs_dir: Path
    output_edges_dir: Path
    output_tables_dir: Path
    output_results_dir: Path
    output_simulations_dir: Path
    output_figures_dir: Path


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level pipeline configuration."""

    columns: ColumnConfig
    threshold: ThresholdConfig
    product_filter: ProductFilterConfig
    null_model: NullModelConfig
    paths: PathsConfig

    years: tuple[int, ...]
    country_filter: tuple[str, ...] = tuple()

    analyze_from_single_file: bool = False
    save_yearly_adjacency_csv: bool = False
    save_simulation_draws: bool = True
    build_dyadic_panel: bool = True

    robustness_specifications: tuple[dict[str, Any], ...] = tuple()


def build_default_config(root_dir: Path | None = None) -> PipelineConfig:
    """Create the default project configuration.

    Parameters
    ----------
    root_dir:
        Optional project root path. If omitted, it is inferred from this file location.
    """
    if root_dir is None:
        root_dir = Path(__file__).resolve().parent

    outputs_dir = root_dir / "outputs"

    paths = PathsConfig(
        root_dir=root_dir,
        data_dir=root_dir.parent / "BACI_datasets",
        single_file_path=root_dir.parent / "BACI_2024_with_descriptions.csv",
        yearly_file_template="BACI_HS92_Y{year}_V202601.csv",
        outputs_dir=outputs_dir,
        output_edges_dir=outputs_dir / "edges",
        output_tables_dir=outputs_dir / "tables",
        output_results_dir=outputs_dir / "results",
        output_simulations_dir=outputs_dir / "simulations",
        output_figures_dir=outputs_dir / "figures",
    )

    base_null_model = NullModelConfig(
        n_simulations=400,
        method="edge_swap_homophily",
        seed=20260403,
        edge_swap_multiplier=10,
        edge_swap_max_tries_multiplier=20,
        homophily_country_codes_file=root_dir.parent / "country_codes_V202601.csv",
        homophily_controls_file=root_dir.parent / "country_controls_by_year.csv",
        homophily_country_code_column="country_code",
        homophily_year_column="year",
        homophily_attribute="continent",
        homophily_attributes=("continent", "income_group", "subregion"),
        homophily_default_group="UNKNOWN",
    )

    return PipelineConfig(
        columns=ColumnConfig(
            year="t",
            exporter="i",
            importer="j",
            hs6="k",
            trade_value="v",
        ),
        threshold=ThresholdConfig(rule="positive", value=1.0, percentile=75.0),
        product_filter=ProductFilterConfig(enabled=False),
        null_model=base_null_model,
        paths=paths,
        years=tuple(range(1995, 2025)),
        country_filter=tuple(),
        analyze_from_single_file=False,
        save_yearly_adjacency_csv=False,
        save_simulation_draws=True,
        build_dyadic_panel=True,
        robustness_specifications=(
            {
                "name": "homophily_plus_wto",
                "null_model": replace(
                    base_null_model,
                    homophily_attributes=("continent", "income_group", "subregion", "wto_member"),
                ),
            },
            {
                "name": "homophily_plus_wto_pta",
                "null_model": replace(
                    base_null_model,
                    homophily_attributes=("continent", "income_group", "subregion", "wto_member", "pta_bloc"),
                ),
            },
            {
                "name": "homophily_plus_wto_regime",
                "null_model": replace(
                    base_null_model,
                    homophily_attributes=(
                        "continent",
                        "income_group",
                        "subregion",
                        "wto_member",
                        "political_regime_bin",
                    ),
                ),
            },
            {
                "name": "homophily_full_controls",
                "null_model": replace(
                    base_null_model,
                    homophily_attributes=(
                        "continent",
                        "income_group",
                        "subregion",
                        "wto_member",
                        "pta_bloc",
                        "political_regime_bin",
                    ),
                ),
            },
            {
                "name": "positive_trade",
                "threshold": ThresholdConfig(rule="positive", value=0.0, percentile=75.0),
            },
            {
                "name": "fixed_1m",
                "threshold": ThresholdConfig(rule="fixed", value=1_000_000.0, percentile=75.0),
            },
            {
                "name": "p90_trade",
                "threshold": ThresholdConfig(rule="percentile", value=0.0, percentile=90.0),
            },
        ),
    )


def clone_config_with_overrides(config: PipelineConfig, overrides: dict[str, Any]) -> PipelineConfig:
    """Return a config clone with controlled override support for robustness runs."""
    updated = config

    if "threshold" in overrides:
        updated = replace(updated, threshold=overrides["threshold"])
    if "product_filter" in overrides:
        updated = replace(updated, product_filter=overrides["product_filter"])
    if "null_model" in overrides:
        updated = replace(updated, null_model=overrides["null_model"])
    if "country_filter" in overrides:
        updated = replace(updated, country_filter=tuple(overrides["country_filter"]))
    if "years" in overrides:
        updated = replace(updated, years=tuple(overrides["years"]))

    return updated


def specification_name(base_name: str, config: PipelineConfig) -> str:
    """Build a deterministic label for saved outputs under one specification."""
    product_tag = "all_products"
    if config.product_filter.enabled:
        product_tag = "product_filtered"

    threshold = config.threshold
    if threshold.rule == "positive":
        threshold_tag = "th_positive"
    elif threshold.rule == "fixed":
        threshold_tag = f"th_fixed_{int(threshold.value)}"
    else:
        threshold_tag = f"th_p{int(threshold.percentile)}"

    country_tag = "all_countries" if not config.country_filter else f"country_subset_{len(config.country_filter)}"

    return f"{base_name}__{product_tag}__{threshold_tag}__{country_tag}"


DEFAULT_CONFIG = build_default_config()
