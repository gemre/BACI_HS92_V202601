"""Plotting utilities for yearly observed-vs-null network statistics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _save_current_figure(output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")


def plot_observed_vs_null(
    results_df: pd.DataFrame,
    observed_col: str,
    null_mean_col: str,
    title: str,
    y_label: str,
    output_base: Path,
) -> None:
    """Plot observed series against null mean over time."""
    plt.figure(figsize=(10, 5.5))
    plt.plot(results_df["year"], results_df[observed_col], marker="o", label="Observed")
    plt.plot(results_df["year"], results_df[null_mean_col], marker="s", label="Null mean")

    plt.title(title)
    plt.xlabel("Year")
    plt.ylabel(y_label)
    plt.grid(alpha=0.3)
    plt.legend()

    _save_current_figure(output_base)
    plt.close()


def plot_p_values(results_df: pd.DataFrame, output_base: Path) -> None:
    """Plot one-sided Monte Carlo p-values over time."""
    plt.figure(figsize=(10, 5.5))
    plt.plot(
        results_df["year"],
        results_df["transitivity_p_value_one_sided"],
        marker="o",
        label="Transitivity p-value",
    )
    plt.plot(
        results_df["year"],
        results_df["triangles_p_value_one_sided"],
        marker="s",
        label="Triangles p-value",
    )

    plt.axhline(0.05, linestyle="--", color="red", linewidth=1.2, label="5% threshold")
    plt.title("One-Sided Monte Carlo p-values")
    plt.xlabel("Year")
    plt.ylabel("p-value")
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.3)
    plt.legend()

    _save_current_figure(output_base)
    plt.close()


def plot_null_histogram_for_year(
    simulation_draws_df: pd.DataFrame,
    year: int,
    statistic: str,
    observed_value: float,
    output_base: Path,
) -> None:
    """Histogram for null distribution in a selected year."""
    year_draws = simulation_draws_df.loc[simulation_draws_df["year"] == year].copy()
    if year_draws.empty:
        return

    plt.figure(figsize=(8, 5))
    plt.hist(year_draws[statistic], bins=40, alpha=0.8, edgecolor="black")
    plt.axvline(observed_value, color="red", linestyle="--", linewidth=2, label="Observed")

    plt.title(f"Null distribution of {statistic} in {year}")
    plt.xlabel(statistic)
    plt.ylabel("Frequency")
    plt.grid(alpha=0.2)
    plt.legend()

    _save_current_figure(output_base)
    plt.close()


def create_all_main_plots(results_df: pd.DataFrame, output_dir: Path) -> None:
    """Create all publication-style core plots."""
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_observed_vs_null(
        results_df=results_df,
        observed_col="observed_transitivity",
        null_mean_col="null_mean_transitivity",
        title="Observed vs Null Mean Transitivity",
        y_label="Global transitivity",
        output_base=output_dir / "observed_vs_null_transitivity",
    )

    plot_observed_vs_null(
        results_df=results_df,
        observed_col="observed_triangles",
        null_mean_col="null_mean_triangles",
        title="Observed vs Null Mean Triangles",
        y_label="Number of triangles",
        output_base=output_dir / "observed_vs_null_triangles",
    )

    plot_p_values(results_df=results_df, output_base=output_dir / "p_values_over_time")
