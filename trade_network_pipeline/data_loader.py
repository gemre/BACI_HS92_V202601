"""Data loading and filtering utilities for BACI-style yearly trade data."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from config import PipelineConfig


LOGGER = logging.getLogger(__name__)


def _ensure_required_columns(df: pd.DataFrame, required_columns: list[str], source: str) -> None:
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing} in source: {source}")


def _rename_to_standard_columns(df: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    cols = config.columns
    rename_map = {
        cols.year: "year",
        cols.exporter: "exporter",
        cols.importer: "importer",
        cols.hs6: "hs6",
        cols.trade_value: "trade_value",
    }

    required_input_cols = list(rename_map.keys())
    _ensure_required_columns(df, required_input_cols, source="input dataframe")

    out = df.rename(columns=rename_map)
    out = out[["year", "exporter", "importer", "hs6", "trade_value"]].copy()
    out["year"] = pd.to_numeric(out["year"], errors="coerce")
    out["trade_value"] = pd.to_numeric(out["trade_value"], errors="coerce")

    # Numeric country ids are far more memory-efficient for large yearly files.
    out["exporter"] = pd.to_numeric(out["exporter"], errors="coerce")
    out["importer"] = pd.to_numeric(out["importer"], errors="coerce")

    out = out.dropna(subset=["year", "exporter", "importer", "trade_value"]).copy()
    out["year"] = out["year"].astype(int)
    out["exporter"] = out["exporter"].astype("int32")
    out["importer"] = out["importer"].astype("int32")

    # Keep product codes as text because leading zeros can matter semantically.
    out["hs6"] = out["hs6"].astype(str)

    # Remove negative values if they appear due to data quirks.
    out = out.loc[out["trade_value"] >= 0].copy()

    return out


def _apply_product_filter(df: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    product_filter = config.product_filter
    if not product_filter.enabled:
        return df

    if not product_filter.hs6_codes and not product_filter.hs6_prefixes:
        LOGGER.warning("Product filter enabled but no hs6 codes/prefixes provided; no product filtering applied.")
        return df

    mask = pd.Series(False, index=df.index)

    if product_filter.hs6_codes:
        target_codes = {str(code) for code in product_filter.hs6_codes}
        mask = mask | df["hs6"].isin(target_codes)

    if product_filter.hs6_prefixes:
        prefixes = tuple(str(prefix) for prefix in product_filter.hs6_prefixes)
        mask = mask | df["hs6"].str.startswith(prefixes)

    return df.loc[mask].copy()


def _apply_country_filter(df: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    if not config.country_filter:
        return df

    selected = {int(code) for code in config.country_filter}
    return df.loc[df["exporter"].isin(selected) & df["importer"].isin(selected)].copy()


def load_single_file_data(config: PipelineConfig) -> pd.DataFrame:
    """Load all years from a single CSV and harmonize columns."""
    if config.paths.single_file_path is None:
        raise ValueError("single_file_path is None, but analyze_from_single_file=True")

    single_path = config.paths.single_file_path
    if not single_path.exists():
        raise FileNotFoundError(f"Single input file not found: {single_path}")

    LOGGER.info("Loading single BACI-style file: %s", single_path)
    # Disable chunked type inference to avoid sporadic mixed-type parse stalls.
    raw = pd.read_csv(single_path, low_memory=False)
    df = _rename_to_standard_columns(raw, config)
    df = _apply_product_filter(df, config)
    df = _apply_country_filter(df, config)
    return df


def load_yearly_file_data(year: int, config: PipelineConfig) -> pd.DataFrame:
    """Load one year from one CSV file using template-based file names."""
    filename = config.paths.yearly_file_template.format(year=year)
    file_path = config.paths.data_dir / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Yearly input file not found for year {year}: {file_path}")

    LOGGER.info("Loading yearly file: %s", file_path)
    # Disable chunked type inference to avoid sporadic mixed-type parse stalls.
    raw = pd.read_csv(file_path, low_memory=False)
    df = _rename_to_standard_columns(raw, config)

    # Some yearly BACI files may not include a year column, so fill from context.
    if "year" not in df.columns or df["year"].isna().all():
        df["year"] = year

    df = df.loc[df["year"] == year].copy()
    df = _apply_product_filter(df, config)
    df = _apply_country_filter(df, config)

    return df


def load_year_data(year: int, config: PipelineConfig, preloaded_data: pd.DataFrame | None = None) -> pd.DataFrame:
    """Load and return standardized data for one analysis year.

    Returns columns: year, exporter, importer, hs6, trade_value.
    """
    if config.analyze_from_single_file:
        if preloaded_data is None:
            preloaded_data = load_single_file_data(config)
        year_df = preloaded_data.loc[preloaded_data["year"] == year].copy()
    else:
        year_df = load_yearly_file_data(year, config)

    if year_df.empty:
        LOGGER.warning("No records after filtering for year %s", year)

    return year_df


def ensure_output_directories(config: PipelineConfig) -> None:
    """Create output directories if they do not already exist."""
    output_paths: list[Path] = [
        config.paths.outputs_dir,
        config.paths.output_edges_dir,
        config.paths.output_tables_dir,
        config.paths.output_results_dir,
        config.paths.output_simulations_dir,
        config.paths.output_figures_dir,
    ]

    for output_path in output_paths:
        output_path.mkdir(parents=True, exist_ok=True)
