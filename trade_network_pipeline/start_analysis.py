"""Start a baseline BACI analysis run.

This starter script runs the baseline specification only, with a moderate
simulation count so you can get results quickly in the notebook.
"""

from __future__ import annotations

from dataclasses import replace

from config import DEFAULT_CONFIG
from main import configure_logging, run_single_specification


def main() -> None:
    configure_logging()

    run_config = replace(
        DEFAULT_CONFIG,
        null_model=replace(DEFAULT_CONFIG.null_model, n_simulations=30),
        build_dyadic_panel=False,
        robustness_specifications=tuple(),
    )

    run_single_specification(run_config, base_name="baseline_run")


if __name__ == "__main__":
    main()
