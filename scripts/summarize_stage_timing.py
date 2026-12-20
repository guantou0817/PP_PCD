#!/usr/bin/env python3
import os
import pandas as pd
from pathlib import Path

MODE = os.environ.get("MODE", "wads")

WADS_INPUTS = {
    "no_dedup": Path("results/wads_stage_timing_nodedup/raw.csv"),
    "dedup": Path("results/wads_stage_timing_dedup/raw.csv"),
}

SYNTHETIC_INPUT_DIR = Path("results/synthetic_stage_timing")

if MODE == "wads":
    OUT_DIR = Path("results/wads_stage_timing_summary")
elif MODE == "synthetic":
    OUT_DIR = Path("results/synthetic_stage_timing_summary")
else:
    raise ValueError(f"Unknown MODE: {MODE}")

OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    frames = []

    if MODE == "wads":
        for dataset, path in WADS_INPUTS.items():
            if not path.exists():
                raise FileNotFoundError(path)

            df = pd.read_csv(path)

            if len(df) != 2500:
                raise ValueError(
                    f"{path}: expected 2500 rows, got {len(df)}"
                )

            df.insert(0, "dataset", dataset)
            frames.append(df)

    else:
        paths = sorted(SYNTHETIC_INPUT_DIR.glob("*/raw.csv"))

        if not paths:
            raise FileNotFoundError(
                f"No synthetic raw.csv found in {SYNTHETIC_INPUT_DIR}"
            )

        for path in paths:
            dataset = path.parent.name
            df = pd.read_csv(path)

            if df.empty:
                raise ValueError(f"{path}: no benchmark rows")

            df.insert(0, "dataset", dataset)
            frames.append(df)

            print(f"Loaded {dataset}: {len(df)} rows")

    return pd.concat(frames, ignore_index=True)


def prepare_data(df):
    df["build_ms"] = df["t_build"] * 1000
    df["planning_ms"] = df["t_plan"] * 1000
    df["phase1_ms"] = df["t_phase1"] * 1000
    df["phase2_ms"] = df["t_phase2"] * 1000

    df["global_stats_ms"] = df["t_global_stats_ms"]

    df["denoising_ms"] = (
        df["phase1_ms"]
        + df["global_stats_ms"]
        + df["phase2_ms"]
    )

    df["total_ms"] = (
        df["build_ms"]
        + df["planning_ms"]
        + df["denoising_ms"]
    )

    df["partition_ms"] = df["t_partition_ms"]
    df["permutation_ms"] = df["t_permutation_ms"]
    df["chunks_ms"] = df["t_chunks_ms"]
    df["estimate_ms"] = df["t_estimate_ms"]
    df["assignment_ms"] = df["t_assignment_ms"]

    return df


METRICS = [
    "n", "regions",
    "build_ms", "planning_ms",
    "partition_ms", "permutation_ms", "chunks_ms",
    "estimate_ms", "assignment_ms",
    "phase1_ms", "global_stats_ms", "phase2_ms",
    "denoising_ms", "total_ms",
    "lambda", "sched_overhead",
    "knn_thread_ms_sum", "knn_thread_ms_max",
    "compute_thread_ms_sum", "compute_thread_ms_max",
]


def make_summary(df, keys):
    return df.groupby(keys, as_index=False)[METRICS].mean()


def main():
    df = prepare_data(load_data())

    summary = make_summary(
        df, ["dataset", "config", "threads"]
    )
    summary.to_csv(OUT_DIR / "summary.csv", index=False)

    by_filter = make_summary(
        df, ["dataset", "filter", "config", "threads"]
    )
    by_filter.to_csv(
        OUT_DIR / "summary_by_filter.csv", index=False
    )

    baseline = summary[summary["threads"] == 1][
        ["dataset", "config", "planning_ms",
         "denoising_ms", "total_ms"]
    ].rename(columns={
        "planning_ms": "planning_t1_ms",
        "denoising_ms": "denoising_t1_ms",
        "total_ms": "total_t1_ms",
    })

    speedup = summary.merge(
        baseline, on=["dataset", "config"], how="left"
    )

    speedup["planning_speedup"] = (
        speedup["planning_t1_ms"] / speedup["planning_ms"]
    )
    speedup["denoising_speedup"] = (
        speedup["denoising_t1_ms"] / speedup["denoising_ms"]
    )
    speedup["total_speedup"] = (
        speedup["total_t1_ms"] / speedup["total_ms"]
    )

    speedup = speedup[[
        "dataset", "config", "threads",
        "planning_ms", "denoising_ms", "total_ms",
        "planning_speedup", "denoising_speedup", "total_speedup",
    ]]

    speedup.to_csv(OUT_DIR / "speedup.csv", index=False)

    print(f"\nMode: {MODE}")
    print(f"Output directory: {OUT_DIR}")
    print(f"Input rows: {len(df)}")
    print(f"Summary rows: {len(summary)}")
    print(f"Per-filter summary rows: {len(by_filter)}")
    print(f"Speedup rows: {len(speedup)}")
    print("\nSummary preview:")
    print(summary.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
