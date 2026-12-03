"""Generate figures from CUDA benchmark summaries."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    project = Path(__file__).resolve().parents[1]
    summary_dir = project / "results" / "summary" / args.run_id
    output_dir = project / "graphs" / args.run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    with (summary_dir / "timing_summary.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))

    with (summary_dir / "speedup_summary.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        speedups = list(csv.DictReader(file))

    for row in rows:
        for field in ["n", "tile", "trials"]:
            row[field] = int(row[field])

        for field in ["mean_ms", "sample_sd_ms"]:
            row[field] = float(row[field])

        if row["gflops_from_mean_time"]:
            row["gflops_from_mean_time"] = float(
                row["gflops_from_mean_time"]
            )

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "figure.dpi": 120,
    })

    labels = {
        "cuda_basic": "Basic",
        "cuda_tiled": "Tiled",
    }

    colours = {
        "cuda_basic": "#2764A5",
        "cuda_tiled": "#D56A16",
    }

    saved = []

    def save(fig, name):
        fig.tight_layout()
        for extension in ["png", "pdf"]:
            fig.savefig(
                output_dir / f"{name}.{extension}",
                dpi=200,
                bbox_inches="tight",
            )
        plt.close(fig)
        saved.append(name)

    def select(campaign, implementation, scope):
        return sorted(
            [
                r for r in rows
                if r["campaign"] == campaign
                and r["implementation"] == implementation
                and r["scope"] == scope
            ],
            key=lambda r: (r["n"], r["tile"]),
        )

    # 1. Primary kernel timings.
    fig, ax = plt.subplots(figsize=(8, 5))

    for implementation in labels:
        selected = select("primary", implementation, "kernel")
        ax.errorbar(
            [r["n"] for r in selected],
            [r["mean_ms"] for r in selected],
            yerr=[r["sample_sd_ms"] for r in selected],
            fmt="o-",
            capsize=4,
            color=colours[implementation],
            label=labels[implementation],
        )

    ax.set(
        title="Primary campaign: GPU kernel time",
        xlabel="Matrix dimension N",
        ylabel="Mean kernel time (ms), error bars ±1 sample SD",
        xticks=[512, 1024, 2048],
    )
    ax.grid(alpha=0.25)
    ax.legend()
    save(fig, "01_primary_kernel_time")

    # 2. Primary kernel throughput.
    fig, ax = plt.subplots(figsize=(8, 5))

    for implementation in labels:
        selected = select("primary", implementation, "kernel")
        ax.plot(
            [r["n"] for r in selected],
            [r["gflops_from_mean_time"] for r in selected],
            "o-",
            color=colours[implementation],
            label=labels[implementation],
        )

    ax.set(
        title="Primary campaign: achieved FP32 kernel throughput",
        xlabel="Matrix dimension N",
        ylabel="GFLOP/s calculated from mean kernel time",
        xticks=[512, 1024, 2048],
    )
    ax.grid(alpha=0.25)
    ax.legend()
    save(fig, "02_primary_kernel_gflops")

    # 3. Kernel versus end-to-end time.
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.5), sharey=True
    )

    for ax, implementation in zip(axes, labels):
        for scope, label, marker in [
            ("kernel", "Kernel", "o"),
            ("end_to_end", "End-to-end", "s"),
        ]:
            selected = select("primary", implementation, scope)
            ax.errorbar(
                [r["n"] for r in selected],
                [r["mean_ms"] for r in selected],
                yerr=[r["sample_sd_ms"] for r in selected],
                marker=marker,
                capsize=4,
                label=label,
            )

        ax.set(
            title=labels[implementation],
            xlabel="Matrix dimension N",
            xticks=[512, 1024, 2048],
        )
        ax.grid(alpha=0.25)
        ax.legend()

    axes[0].set_ylabel("Mean time (ms), ±1 sample SD")
    fig.suptitle("Primary campaign: kernel and end-to-end time")
    save(fig, "03_kernel_vs_end_to_end")

    # 4. Primary speedup, with explicit baseline.
    fig, ax = plt.subplots(figsize=(8, 5))

    for scope, label in [
        ("kernel", "Kernel"),
        ("end_to_end", "End-to-end"),
    ]:
        selected = sorted(
            [
                r for r in speedups
                if r["campaign"] == "primary"
                and r["scope"] == scope
            ],
            key=lambda r: int(r["n"]),
        )
        ax.plot(
            [int(r["n"]) for r in selected],
            [
                float(r["basic_over_tiled_speedup"])
                for r in selected
            ],
            "o-",
            label=label,
        )

    ax.axhline(1, color="grey", linestyle="--")
    ax.set(
        title="Primary campaign: tiled speedup over basic",
        xlabel="Matrix dimension N",
        ylabel="Basic mean time / tiled mean time",
        xticks=[512, 1024, 2048],
    )
    ax.grid(alpha=0.25)
    ax.legend()
    save(fig, "04_primary_speedup")

    # 5. Original tile sweep, kept separate from primary.
    fig, ax = plt.subplots(figsize=(8, 5))

    for implementation in labels:
        selected = select("tile_sweep", implementation, "kernel")
        ax.errorbar(
            [r["tile"] for r in selected],
            [r["mean_ms"] for r in selected],
            yerr=[r["sample_sd_ms"] for r in selected],
            fmt="o-",
            capsize=4,
            color=colours[implementation],
            label=labels[implementation],
        )

    ax.set(
        title="Tile sweep: kernel time at N=1024",
        xlabel="Block/tile dimension T",
        ylabel="Mean kernel time (ms), ±1 sample SD",
        xticks=[8, 16, 32],
    )
    ax.grid(alpha=0.25)
    ax.legend()
    save(fig, "05_tile_sweep")

    # 6. Show between-round variation without pooling rounds.
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.5), sharey=True
    )

    for ax, implementation in zip(axes, labels):
        for round_number, order in [
            (1, "8 → 16 → 32"),
            (2, "32 → 16 → 8"),
        ]:
            selected = sorted(
                [
                    r for r in rows
                    if r["campaign"] == "order_check"
                    and r["implementation"] == implementation
                    and r["scope"] == "kernel"
                    and r["source_file"].startswith(
                        f"order_round{round_number}_"
                    )
                ],
                key=lambda r: r["tile"],
            )

            ax.errorbar(
                [r["tile"] for r in selected],
                [r["mean_ms"] for r in selected],
                yerr=[r["sample_sd_ms"] for r in selected],
                fmt="o-",
                capsize=4,
                label=f"Round {round_number}: {order}",
            )

        ax.set(
            title=labels[implementation],
            xlabel="Block/tile dimension T",
            xticks=[8, 16, 32],
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Mean kernel time (ms), ±1 sample SD")
    fig.suptitle("Order check at N=1024: rounds shown separately")
    save(fig, "06_order_check_variation")

    for name in saved:
        print(f"Saved: {name}.png and .pdf")

    print("\nOutput folder:", output_dir)


if __name__ == "__main__":
    main()