# Scalability：WADS sequence 11 合併連續 scan

- 點雲：`scripts/merge_frames.py --seq-dir data/wads/11 --start 0 --counts 1 2 4 8 16`，
  用 poses.txt 把前 1/2/4/8/16 個 scan 轉到第一個 scan 的座標系；去重後 116k / 231k / 464k / 927k / 1.85M 點
- 機器：課程工作站計算節點，`run -c 8`（`CPUS=8 scripts/run_on_workstation.sh`，`EXTRA="--dump-only seq P5:8"`）
- 設定：seq + P1/P2/P2g/P3/P4/P5 × 1/2/4/6/8 threads × 4 filters；1 warm-up + 10 次取中位數
- 正確性：seq 與 P5 T=8 的 40 個 label 和 Python 標準答案逐點一致（`consistency.csv`）
- 只量效能：合併後點到原點的距離不是量測時的距離，DROR/DSOR 的 precision/recall 沒有意義

`scaling.csv` 與 `fig_scal_*.png` 由 `scripts/analyze_scaling.py --threads 8` 產生。
