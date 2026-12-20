# 敏感度實驗（P3）：區域數 M 與 P5 抽樣比例

- 機器：本地 i9-13900KF，只用 P 核（`taskset -c 0-15`，`OMP_PROC_BIND=close OMP_PLACES=cores`），T = 8
- 資料：WADS 序列 11（039498、039523、039548、039573、039599）、15、30 各 5 個等距 frame，共 15 個 × 4 濾波
- 每組 1 次 warm-up + 10 次取中位數，`--verify` mismatch 全部為 0（25080 次執行）
- `regions_r{R}.csv`：`--regions-per-thread R`，R = 1–128（M = 8–1024），設定 P2 P3 P4 P5
- `sample_s{s}.csv`：`--sample s`，s = 0.005–0.2，設定 P5（預設 R = 16）
- 執行紀錄：`../sensitivity.log`；結論見專案 README 的 P3 段落
