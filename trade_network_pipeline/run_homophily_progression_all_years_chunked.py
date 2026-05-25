from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run staged homophily progression for all years in resumable chunks."
    )
    parser.add_argument("--start-year", type=int, default=1995)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--chunk-size", type=int, default=2)
    parser.add_argument("--n-sims", type=int, default=30)
    parser.add_argument("--swap-multiplier", type=int, default=1)
    parser.add_argument("--swap-max-tries-multiplier", type=int, default=2)
    parser.add_argument("--tag", type=str, default="analysis2_high30_allyears")
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop immediately if any chunk fails.",
    )
    return parser.parse_args()


def chunk_years(start_year: int, end_year: int, chunk_size: int) -> list[list[int]]:
    years = list(range(start_year, end_year + 1))
    return [years[i : i + chunk_size] for i in range(0, len(years), chunk_size)]


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    runner = project_root / "run_homophily_progression_milestones.py"

    if not runner.exists():
        raise FileNotFoundError(f"Runner not found: {runner}")

    chunks = chunk_years(args.start_year, args.end_year, args.chunk_size)
    print(
        f"Starting chunked all-years run: years={args.start_year}-{args.end_year}, "
        f"chunk_size={args.chunk_size}, chunks={len(chunks)}, n_sims={args.n_sims}"
    )

    failures = 0
    for idx, years_chunk in enumerate(chunks, start=1):
        years_str = " ".join(str(y) for y in years_chunk)
        print(f"\n[{idx}/{len(chunks)}] Running chunk years: {years_str}")
        cmd = [
            sys.executable,
            str(runner),
            "--n-sims",
            str(args.n_sims),
            "--years",
            *[str(y) for y in years_chunk],
            "--swap-multiplier",
            str(args.swap_multiplier),
            "--swap-max-tries-multiplier",
            str(args.swap_max_tries_multiplier),
            "--tag",
            args.tag,
        ]

        completed = subprocess.run(cmd, cwd=str(project_root))
        if completed.returncode != 0:
            failures += 1
            print(f"Chunk failed with exit code {completed.returncode}")
            if args.stop_on_error:
                break

    output_file = (
        project_root
        / "outputs"
        / "results"
        / f"analysis2_homophily_progression_milestone_years_{args.n_sims}sims_{args.tag}.csv"
    )
    print(f"\nFinished chunked run with failures={failures}")
    print(f"Checkpoint/output file: {output_file}")


if __name__ == "__main__":
    main()
