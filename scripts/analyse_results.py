"""Summarise uninstrumented CUDA benchmark CSVs."""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()

    experiment = args.experiment.resolve()
    project = Path(__file__).resolve().parents[1]

    output_dir = project / "results" / "summary" / experiment.name
    output_dir.mkdir(parents=True, exist_ok=True)

    implementations = ["cuda_basic", "cuda_tiled"]
    scopes = ["h2d_host", "kernel", "d2h_host", "end_to_end"]

    summaries = []
    speedups = []
    file_count = 0

    for campaign in ["primary", "tile_sweep", "order_check"]:
        folder = experiment / "results" / "raw" / campaign
        files = sorted(folder.glob("*.csv"))

        expected_files = 6 if campaign == "order_check" else 3

        if len(files) != expected_files:
            raise ValueError(
                f"{campaign}: expected {expected_files} CSVs, "
                f"found {len(files)}."
            )

        for source in files:
            with source.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

            expected_records = {
                (implementation, str(trial), scope)
                for implementation in implementations
                for trial in range(10)
                for scope in scopes
            }

            actual_records = {
                (r["implementation"], r["trial"], r["scope"])
                for r in rows
            }

            if len(rows) != 80 or actual_records != expected_records:
                raise ValueError(f"Unexpected records: {source.name}")

            dimensions = {(int(r["n"]), int(r["tile"])) for r in rows}

            if len(dimensions) != 1:
                raise ValueError(f"Mixed configurations: {source.name}")

            n, tile = dimensions.pop()
            groups = defaultdict(list)
            errors = defaultdict(list)

            for row in rows:
                seconds = float(row["seconds"])
                error = float(row["max_abs_error"])

                if (
                    not math.isfinite(seconds)
                    or seconds <= 0
                    or not math.isfinite(error)
                    or error < 0
                ):
                    raise ValueError(f"Invalid measurement: {source.name}")

                key = (row["implementation"], row["scope"])
                groups[key].append(seconds)
                errors[key].append(error)

            means = {}

            for implementation in implementations:
                for scope in scopes:
                    key = (implementation, scope)
                    times = groups[key]

                    mean = statistics.mean(times)
                    sd = statistics.stdev(times)
                    means[key] = mean

                    compute_scope = scope in ["kernel", "end_to_end"]

                    summaries.append({
                        "campaign": campaign,
                        "source_file": source.name,
                        "implementation": implementation,
                        "n": n,
                        "tile": tile,
                        "scope": scope,
                        "trials": len(times),
                        "mean_ms": mean * 1000,
                        "sample_sd_ms": sd * 1000,
                        "median_ms": statistics.median(times) * 1000,
                        "min_ms": min(times) * 1000,
                        "max_ms": max(times) * 1000,
                        "cv_percent": 100 * sd / mean,
                        "gflops_from_mean_time": (
                            2.0 * n**3 / (mean * 1e9)
                            if compute_scope else ""
                        ),
                        "max_abs_error": max(errors[key]),
                    })

            for scope in ["kernel", "end_to_end"]:
                basic = means[("cuda_basic", scope)]
                tiled = means[("cuda_tiled", scope)]

                speedups.append({
                    "campaign": campaign,
                    "source_file": source.name,
                    "n": n,
                    "tile": tile,
                    "scope": scope,
                    "basic_mean_ms": basic * 1000,
                    "tiled_mean_ms": tiled * 1000,
                    "basic_over_tiled_speedup": basic / tiled,
                    "time_reduction_percent": (
                        100 * (basic - tiled) / basic
                    ),
                })

            file_count += 1

    write_csv(output_dir / "timing_summary.csv", summaries)
    write_csv(output_dir / "speedup_summary.csv", speedups)

    print(f"Validated {file_count} benchmark CSV files.")
    print(f"Saved {len(summaries)} timing summary rows.")
    print(f"Saved {len(speedups)} speedup summary rows.")

    print("\nPRIMARY CAMPAIGN")
    for row in speedups:
        if row["campaign"] == "primary":
            print(
                f"N={row['n']:4} | {row['scope']:12} | "
                f"basic={row['basic_mean_ms']:.3f} ms | "
                f"tiled={row['tiled_mean_ms']:.3f} ms | "
                f"speedup={row['basic_over_tiled_speedup']:.3f}x"
            )

    print("\nOutput folder:", output_dir)


if __name__ == "__main__":
    main()