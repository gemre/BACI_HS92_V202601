"""Backfill missing years in cumulative all-years outputs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

SPEC_NAME = "zz_notebook_all_years__all_products__th_positive__all_countries"
RESULTS_FILE = Path(
    r"c:\Users\gence\Desktop\BACI_HS92_V202601\trade_network_pipeline\outputs\results"
) / f"yearly_null_model_results_{SPEC_NAME}.csv"
APPEND_SCRIPT = Path(
    r"c:\Users\gence\Desktop\BACI_HS92_V202601\trade_network_pipeline\append_single_year.py"
)
ALL_YEARS = list(range(1995, 2025))


def get_present_years() -> set[int]:
    if not RESULTS_FILE.exists():
        return set()
    df = pd.read_csv(RESULTS_FILE)
    if "year" not in df.columns or df.empty:
        return set()
    return {int(y) for y in df["year"].dropna().astype(int).tolist()}


def main() -> None:
    for pass_idx in range(1, 4):
        present = get_present_years()
        missing = [y for y in ALL_YEARS if y not in present]

        if not missing:
            print("[INFO] No missing years remain.")
            break

        print(f"[INFO] Pass {pass_idx}: missing years = {missing}")

        for year in missing:
            cmd = [sys.executable, str(APPEND_SCRIPT), "--year", str(year)]
            print(f"[INFO] Filling year {year}")
            completed = subprocess.run(cmd, capture_output=True, text=True)
            if completed.returncode != 0:
                print(f"[ERROR] Year {year} failed with code {completed.returncode}")
                print(completed.stdout)
                print(completed.stderr)
            else:
                print(completed.stdout.strip())

    present = sorted(get_present_years())
    print(f"[INFO] Final year count: {len(present)}")
    if present:
        print(f"[INFO] Year range: {present[0]}-{present[-1]}")
        print(f"[INFO] Present years: {present}")


if __name__ == "__main__":
    main()
