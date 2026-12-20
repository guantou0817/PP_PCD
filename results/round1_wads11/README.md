# Round 1：WADS sequence 11（5 個 frame）

- frames：039498、039523、039548、039573、039599（102 個 frame 中等距取 5 個；去重後每個約 11.6–12.2 萬點）
- 機器：課程工作站計算節點 Intel i5-10500（`run -c 6`），GCC 12.2，`-O2 -ffp-contract=off`
- 設定：seq + P1/P2/P2g/P3/P4/P5 × 1/2/4/6 threads × ror/sor/dror/dsor；每組 1 次 warm-up + 10 次，取中位數
- 執行方式：`scripts/run_on_workstation.sh`（每個 frame × filter 申請一次 6 核心）
- 正確性：500 個 label 和 Python 標準答案逐點一致（`consistency.csv`），5500 次執行的 `--verify` mismatch 都是 0

檔案：`raw.csv` 原始紀錄、`per_frame.csv` / `summary.csv` 由 `scripts/analyze.py` 產生、`fig_*.png` 圖、`env.txt` 機器資訊。
