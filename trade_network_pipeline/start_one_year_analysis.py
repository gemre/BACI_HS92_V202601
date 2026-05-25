"""Run a one-year BACI trade-network analysis for quick validation."""

from __future__ import annotations

from dataclasses import replace

from config import DEFAULT_CONFIG
from main import configure_logging, run_single_specification


def main() -> None:
    configure_logging()

    run_config = replace(
        DEFAULT_CONFIG,
        years=(1995,),
        null_model=replace(DEFAULT_CONFIG.null_model, n_simulations=3),
        build_dyadic_panel=False,
        robustness_specifications=tuple(),
    )

    run_single_specification(run_config, base_name="one_year_1995")


if __name__ == "__main__":
    main()
