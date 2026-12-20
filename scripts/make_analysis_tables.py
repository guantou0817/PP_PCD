#!/usr/bin/env python3
import os
import pandas as pd
from pathlib import Path

MODE = os.environ.get("MODE", "wads")

if MODE == "wads":
    BASE = Path("results/wads_stage_timing_summary")
elif MODE == "synthetic":
    BASE = Path("results/synthetic_stage_timing_summary")
else:
    raise ValueError(f"Unknown MODE: {MODE}")

OUT = BASE / "tables"
OUT.mkdir(parents=True, exist_ok=True)

summary = pd.read_csv(BASE / "summary.csv")
by_filter = pd.read_csv(BASE / "summary_by_filter.csv")
speedup = pd.read_csv(BASE / "speedup.csv")

KEYS = ["dataset", "config", "threads"]


def save_table(df, filename):
    df.to_csv(OUT / f"{filename}.csv", index=False)
    return df


def pct_change(new, old):
    return (new / old - 1) * 100


tables = {}

# ============================================================
# Table 1: Overall Performance
# ============================================================
t1 = summary.merge(
    speedup[KEYS + [
        "planning_speedup",
        "denoising_speedup",
        "total_speedup",
    ]],
    on=KEYS,
    how="left",
)

t1 = t1[[
    "dataset", "config", "threads",
    "build_ms", "planning_ms", "denoising_ms", "total_ms",
    "planning_speedup", "denoising_speedup", "total_speedup",
]]

tables["Table 1 - Overall Performance"] = save_table(
    t1, "table1_overall_performance"
)

# ============================================================
# Table 2: Stage-level Breakdown
# ============================================================
t2 = summary[[
    "dataset", "config", "threads",
    "build_ms",
    "partition_ms", "permutation_ms", "chunks_ms",
    "estimate_ms", "assignment_ms",
    "phase1_ms", "global_stats_ms", "phase2_ms",
    "planning_ms", "denoising_ms", "total_ms",
]].copy()

for stage in [
    "partition_ms", "permutation_ms", "chunks_ms",
    "estimate_ms", "assignment_ms",
]:
    name = stage.replace("_ms", "_pct_of_planning")
    t2[name] = t2[stage] / t2["planning_ms"] * 100

tables["Table 2 - Stage-level Breakdown"] = save_table(
    t2, "table2_stage_breakdown"
)

# ============================================================
# Table 3: Workload Estimation Effectiveness
# ============================================================
p3 = summary[summary["config"] == "P3"].copy()
p3 = p3[[
    "dataset", "threads",
    "planning_ms", "denoising_ms", "total_ms",
]].rename(columns={
    "planning_ms": "p3_planning_ms",
    "denoising_ms": "p3_denoising_ms",
    "total_ms": "p3_total_ms",
})

t3 = summary[summary["config"].isin(["P4", "P5"])].merge(
    p3, on=["dataset", "threads"], how="left"
)

t3["planning_change_vs_p3_pct"] = pct_change(
    t3["planning_ms"], t3["p3_planning_ms"]
)
t3["denoising_change_vs_p3_pct"] = pct_change(
    t3["denoising_ms"], t3["p3_denoising_ms"]
)
t3["total_change_vs_p3_pct"] = pct_change(
    t3["total_ms"], t3["p3_total_ms"]
)

t3["denoising_saving_ms"] = (
    t3["p3_denoising_ms"] - t3["denoising_ms"]
)
t3["planning_overhead_ms"] = (
    t3["planning_ms"] - t3["p3_planning_ms"]
)
t3["net_total_saving_ms"] = (
    t3["p3_total_ms"] - t3["total_ms"]
)

t3 = t3[[
    "dataset", "config", "threads",
    "estimate_ms", "assignment_ms",
    "planning_ms", "p3_planning_ms",
    "planning_overhead_ms",
    "denoising_ms", "p3_denoising_ms",
    "denoising_saving_ms",
    "total_ms", "p3_total_ms",
    "net_total_saving_ms",
    "planning_change_vs_p3_pct",
    "denoising_change_vs_p3_pct",
    "total_change_vs_p3_pct",
]]

tables["Table 3 - Workload Estimation Effectiveness"] = save_table(
    t3, "table3_workload_estimation"
)

# ============================================================
# Table 4: Dataset Scale & Distribution (Synthetic only)
# ============================================================
if MODE == "synthetic":
    compare_cols = [
        "build_ms", "planning_ms",
        "partition_ms", "permutation_ms", "chunks_ms",
        "estimate_ms", "assignment_ms",
        "phase1_ms", "global_stats_ms", "phase2_ms",
        "denoising_ms", "total_ms",
    ]

    # Compare each synthetic dataset against mixed_10000.
    baseline = summary[
        summary["dataset"] == "mixed_10000"
    ][["config", "threads"] + compare_cols].copy()

    t4 = summary[
        summary["dataset"] != "mixed_10000"
    ].merge(
        baseline,
        on=["config", "threads"],
        suffixes=("", "_mixed_10000"),
        how="left",
    )

    for col in compare_cols:
        t4[f"{col}_change_vs_mixed_10000_pct"] = pct_change(
            t4[col], t4[f"{col}_mixed_10000"]
        )

    # Also provide a direct mixed_100000 vs clustered_100000 comparison.
    mixed_100k = summary[
        summary["dataset"] == "mixed_100000"
    ][["config", "threads"] + compare_cols].copy()

    clustered_100k = summary[
        summary["dataset"] == "clustered_100000"
    ][["config", "threads"] + compare_cols].copy()

    distribution = mixed_100k.merge(
        clustered_100k,
        on=["config", "threads"],
        suffixes=("_mixed_100000", "_clustered_100000"),
        how="inner",
    )

    for col in compare_cols:
        distribution[f"{col}_clustered_change_pct"] = pct_change(
            distribution[f"{col}_clustered_100000"],
            distribution[f"{col}_mixed_100000"],
        )

    t4.to_csv(OUT / "table4_scale_comparison.csv", index=False)
    distribution.to_csv(
        OUT / "table4_distribution_comparison.csv", index=False
    )

    tables["Table 4 - Dataset Scale Comparison"] = t4
    tables["Table 4 - Dataset Distribution Comparison"] = distribution

else:
    # ========================================================
    # Table 4: DEDUP vs NO DEDUP (original WADS analysis)
    # ========================================================
    no = summary[summary["dataset"] == "no_dedup"].copy()
    de = summary[summary["dataset"] == "dedup"].copy()

    compare_cols = [
        "build_ms", "planning_ms",
        "partition_ms", "permutation_ms", "chunks_ms",
        "estimate_ms", "assignment_ms",
        "phase1_ms", "global_stats_ms", "phase2_ms",
        "denoising_ms", "total_ms",
    ]

    t4 = no[["config", "threads"] + compare_cols].merge(
        de[["config", "threads"] + compare_cols],
        on=["config", "threads"],
        suffixes=("_no_dedup", "_dedup"),
    )

    for col in compare_cols:
        t4[f"{col}_reduction_pct"] = (
            1 - t4[f"{col}_dedup"] / t4[f"{col}_no_dedup"]
        ) * 100

    tables["Table 4 - DEDUP vs NO DEDUP"] = save_table(
        t4, "table4_dedup_comparison"
    )

# ============================================================
# Table 5: Filter-specific Performance
# ============================================================
filter_baseline = by_filter[by_filter["threads"] == 1][[
    "dataset", "filter", "config",
    "planning_ms", "denoising_ms", "total_ms",
]].rename(columns={
    "planning_ms": "planning_t1_ms",
    "denoising_ms": "denoising_t1_ms",
    "total_ms": "total_t1_ms",
})

t5 = by_filter.merge(
    filter_baseline,
    on=["dataset", "filter", "config"],
    how="left",
)

t5["planning_speedup"] = (
    t5["planning_t1_ms"] / t5["planning_ms"]
)
t5["denoising_speedup"] = (
    t5["denoising_t1_ms"] / t5["denoising_ms"]
)
t5["total_speedup"] = (
    t5["total_t1_ms"] / t5["total_ms"]
)

t5 = t5[[
    "dataset", "filter", "config", "threads",
    "planning_ms", "denoising_ms", "total_ms",
    "planning_speedup", "denoising_speedup", "total_speedup",
    "estimate_ms", "assignment_ms", "lambda",
]]

tables["Table 5 - Filter-specific Performance"] = save_table(
    t5, "table5_filter_performance"
)

# ============================================================
# Export Markdown report
# ============================================================
report_title = (
    "Synthetic Stage-level Timing Analysis"
    if MODE == "synthetic"
    else "WADS Stage-level Timing Analysis"
)

with open(OUT / "tables.md", "w", encoding="utf-8") as f:
    f.write(f"# {report_title}\n\n")
    f.write(
        "All timing values are in milliseconds (ms), unless stated otherwise.\n\n"
    )

    if MODE == "wads":
        f.write(
            "Speedup is measured against T=1. "
            "Percentage reductions are positive when DEDUP is faster.\n\n"
        )
    else:
        f.write(
            "Speedup is measured against T=1. "
            "Dataset comparisons use mixed_10000 as the scale baseline. "
            "Distribution comparisons use mixed_100000 as the baseline.\n\n"
        )

    for title, df in tables.items():
        f.write(f"## {title}\n\n")
        f.write(df.round(4).to_markdown(index=False))
        f.write("\n\n")

print(f"Mode: {MODE}")
print("Analysis tables generated successfully.")
print(f"Output directory: {OUT}\n")

for title, df in tables.items():
    print(f"{title}: {len(df)} rows")

print("\nGenerated files:")
for path in sorted(OUT.iterdir()):
    print(f"  {path.name}")
