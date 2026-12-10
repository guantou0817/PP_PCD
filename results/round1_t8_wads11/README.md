# Round 1（8 threads 版）：WADS sequence 11，5 個 frame

本組統一最多 8 個 thread，取代 `results/round1_wads11/`（那一輪是 `run -c 6`、T 最多 6）。

- frames：039498、039523、039548、039573、039599（102 個 frame 中等距取 5 個；去重後每個約 11.6–12.2 萬點）
- 機器：課程工作站計算節點（12 vCPU 虛擬機，實體 Intel i5-10500 = 6 核 12 執行緒），`run -c 8`；
  實際跑在 cmpt046 與 cmpt047 兩個節點（`raw.csv` 的 host 欄位）。GCC 12.2，`-O2 -ffp-contract=off`
- 設定：seq + P1/P2/P2g/P3/P4/P5 × 1/2/4/6/8 threads × ror/sor/dror/dsor；每組 1 次 warm-up + 10 次，取中位數
- 執行方式：`CPUS=8 scripts/run_on_workstation.sh`
- 正確性：620 個 label 和 Python 標準答案逐點一致（`consistency.csv`），6820 次執行的 `--verify` mismatch 都是 0
- 節點負載（`load1` 欄位）：中位數約 1.5、最大約 2.6，各 thread 數之間差不多

檔案：`raw.csv` 原始紀錄、`per_frame.csv` / `summary.csv` 由 `scripts/analyze.py` 產生、`fig_*.png` 圖、`env.txt` 機器資訊。
