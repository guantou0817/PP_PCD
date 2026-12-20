# Evaluation（草稿，Person 1）

> 數字來自 `results/round1_t8_wads11/` 與 `results/scal_wads11/`，表格見 `tables.md`，圖見 `fig_eval_*.png`。
> 重新產生：`python scripts/make_report.py --round results/round1_t8_wads11 --scal results/scal_wads11 --out results/report`
> 標 **[待確認]** 的地方需要組員補資料或確認。

## 5.1 Experimental Setup

**Platform.** All experiments run on a compute node of the course workstation: a virtual machine exposing
12 vCPUs on an Intel Core i5-10500 (6 physical cores, 12 hardware threads). Jobs are submitted through Slurm
with 8 vCPUs (`run -c 8`); threads are pinned with `OMP_PROC_BIND=close`, `OMP_PLACES=cores`. The code is
compiled with GCC 12.2 at `-O2 -ffp-contract=off` (the latter keeps float32 rounding identical to NumPy, so
results can be compared point by point). The node may be shared with other users; we record the 1-minute
load average with every run (median ≈ 1.5 during the WADS runs).

**Dataset.** We use sequence 11 of the WADS dataset (102 scans, ~202k raw points per scan). About 43% of the
raw points are exact duplicates; after de-duplication each scan holds 116k–122k points. Five evenly spaced
scans (039498, 039523, 039548, 039573, 039599) form the main benchmark. Points labelled 110 are treated as
snow for precision/recall.

**Scalability set.** Because every WADS scan has roughly the same size, we build larger clouds by merging
1, 2, 4, 8 and 16 consecutive scans into the first scan's coordinate frame using the provided poses,
giving 116k, 231k, 464k, 927k and 1.85M points. These clouds are used for performance only: DROR and DSOR
thresholds depend on the distance to the sensor, which is not meaningful for points from other scans.

**Filters and parameters.** ROR (r = 0.25 m, k = 3), SOR (k = 3, α = 0.01), DROR (β = 3, azimuth 0.4°,
k = 3) and DSOR (k = 3, α = 0.01, range multiplier 0.05), matching the reference implementation
(hgupta01/LiDAR-in-Adverse-Weather-Evaluation).

**Configurations.** The sequential baseline (one thread, no scheduling) and six parallel variants:
P1 static, P2 dynamic, P2 guided, P3 KD-order + dynamic, P4 LPT with W = N_j, and P5 LPT with W = N_j·V_j
(sampled node visits). Thread counts are T = 1, 2, 4, 6, 8.

**Methodology.** Each (scan, filter, configuration, T) combination runs 1 warm-up + 10 timed repetitions,
each in a separate process; we report the median. Speedup is S_T = τ_seq / τ_T, where both times are
end-to-end (KD-tree build + planning + filtering, file I/O excluded). Averages over filters and scans use the
geometric mean for speedup and the arithmetic mean for λ = max busy time / mean busy time.

## 5.2 Correctness and Denoising Quality

Every parallel configuration produces exactly the same keep/remove decision as the sequential code and the
Python reference: 620 label files (5 scans × 4 filters × 31 configuration/thread combinations) and 40 label
files on the merged clouds show zero mismatches, and the built-in `--verify` check reports zero mismatches in
all 6,820 timed runs of the main benchmark (Table A).

Denoising quality differs a lot between filters (Table A, `fig_eval_accuracy.png`). The two distance-adaptive
filters are far better on snow: DROR reaches precision 0.79 / recall 0.73 and DSOR 0.58 / 0.88, while ROR and
SOR stay below 0.16 precision because their fixed thresholds also remove sparse distant points. This agrees with
the trend reported by the reference work. **[待確認：跟原論文的數字比對一下是否同一個量級]**

## 5.3 Thread Scaling

Table B and `fig_eval_threads.png` (a) show end-to-end speedup. P3 (KD order + dynamic) is the fastest at T = 2, 6 and 8
(at T = 4 it is within 1% of P4), reaching 4.77× at T = 8, followed by P2 dynamic (4.36×). P1 static is the slowest
(3.63×). The ranking is the same for all four filters (Table C), because all four run the same fixed-k
neighbour query and only the final decision differs.

P3 and P4/P5 already reach 1.09–1.11× at T = 1. These configurations visit points in KD-tree order, so
consecutive queries touch nearby tree nodes and data, which improves cache reuse even without parallelism.

## 5.4 Load Balance

Load imbalance (Table D, `fig_eval_threads.png` (b)) separates the configurations into two groups.
Dynamic scheduling (P2, P3) keeps λ ≤ 1.03 at every thread count. Assignments fixed before execution
(P1 static, P4 and P5 LPT) are balanced up to T = 4 (λ ≈ 1.06–1.07) but jump to λ ≈ 1.24–1.30 at T = 6 and 8.

The node's load average does not change between thread counts, so interference from other jobs is unlikely
to explain the jump. A more likely cause is that the virtual CPUs do not run at equal speed once more than four
are busy (for example, when two vCPUs share one physical core). A static plan cannot react to this, while
dynamic scheduling hands more work to the faster threads. In other words, on this platform the dominant source
of imbalance at high thread counts is the hardware, not the variation of per-point cost, and LPT's cost model
cannot correct for it.

P5's more accurate cost model does not pay off here: it is slower than P4 at every T ≥ 2, and its sampling step
costs 1.9 ms, or 6.3% of the total time at T = 8. **[待確認：P2 的 cost model 結論是否一致]**

## 5.5 Time Breakdown and Amdahl Limit

At T = 8 (Table E, `fig_eval_breakdown.png`), the parallel KD-tree build still takes about 8 ms, compared with
16 ms sequentially, while filtering drops from 95 ms to 16 ms with P3 (6.0×). The build therefore grows from 15%
of the sequential time to 34% of P3's time and becomes the main limit on end-to-end speedup.
Faster tree construction would help more than further scheduling improvements.

## 5.6 Scalability with Cloud Size

Sequential time grows slightly faster than linearly, from 110 ms at 116k points to 2.98 s at 1.85M points
(Table F, `fig_eval_scaling.png` (a)), as expected for KD-tree construction and query.

At T = 8 (Table F, `fig_eval_scaling.png` (b)), P3 keeps a speedup of about 5× across all sizes, and P4/P5
improve slowly with size (4.05 → 4.44 and 3.85 → 4.31). For P5, the sampling overhead falls from 7.3% to 3.7%
of the total time. P2 dynamic and P2 guided, in contrast, drop sharply at 1.85M points (4.24 → 3.11 and
4.18 → 3.21) even though their λ stays low (Table G). The loss is therefore not imbalance but slower filtering
per point: at 1.85M points P2's filtering phase takes 690 ms against P3's 336 ms. We attribute this to
memory locality. Once the tree and points no longer fit in the cache, processing points in their original
order makes neighbouring queries touch distant parts of the tree, while P3's KD order keeps them close.
**[待確認：請 P3 用 `scripts/perf_cache.sh` 在 1.85M 點的點雲上量 P2 與 P3 的 cache miss，用來支持這個解釋]**

## 5.7 Summary

1. All parallel configurations are exact: no point-level differences from the sequential code or the reference.
2. P3 (KD order + dynamic) is the best configuration overall: 4.77× at T = 8 on WADS scans and about 5× on up to 1.85M points.
3. Dynamic scheduling is robust to uneven vCPU speed on a shared virtual machine; static and LPT plans are not (λ ≈ 1.25–1.3 at T ≥ 6).
4. The sampled cost model (P5) does not beat the simpler P4 on this workload.
5. At high thread counts, KD-tree construction (about one third of the time) limits end-to-end speedup; for large clouds, memory locality matters more than load balance.

## Threats to Validity

- One platform only: a shared virtual machine with 6 physical cores; T = 8 uses hyper-threads.
- One weather sequence (WADS 11); the scalability clouds come from merged scans and are not real single scans.
- Runs were spread over two compute nodes (cmpt046 and cmpt047) with the same CPU model.
