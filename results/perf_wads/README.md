# WADS 實測 cache miss（P3）

- `INPUT=<frame> CPUS=0-15 THREADS=8 REPEAT=<r> ./scripts/perf_cache.sh`，本地 i9-13900KF 只用 P 核，`OMP_WAIT_POLICY=passive`
- `perf_116k.csv`：序列 11 的 039498（去重後 115,881 點），REPEAT=40
- `perf_1851k.csv`：`scripts/merge_frames.py --seq-dir data/wads/11 --start 0 --counts 16` 產生的 s11_f0000_n16（去重後 1,851,550 點），REPEAT=5
- 欄位：config, threads, event, count；`core.*` 是只算 P 核的計數
