# 本地 i9（只用 P 核）WADS benchmark（P3）

- 機器：i9-13900KF，`taskset -c 0-15` 只用 8 個 P 核，`OMP_PROC_BIND=close OMP_PLACES=cores`
- frames：序列 11（039498、039523、039548、039573、039599，和工作站 round 1 相同）、15、30 各 5 個等距 frame
- 設定：seq + P1/P2/P2g/P3/P4/P5 × 1/2/4/6/8 threads × 4 濾波；1 warm-up + 10 次，`--verify` mismatch 全部為 0
- `raw.csv` 原始紀錄（`scripts/bench.py`），`summary.csv` / `per_frame.csv` / `fig_*.png` 由 `scripts/analyze.py` 產生
