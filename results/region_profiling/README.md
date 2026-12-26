# 區域層級剖析（P2，PR #6）

`denoise --region-csv FILE` 輸出的每個區域明細：點數、估計工作量 W_j、實際執行時間、分配到的 thread。

- `region_p4.csv`、`region_p5.csv`：SOR、T = 8、M = 128 個區域、合成點雲 10,000 點
- 欄位：`filter,config,threads,region_id,region_points,workload,execution_time_ms,assigned_thread`
- 真實 WADS 上「估計 vs 實際」的相關係數與模擬 λ 用 `src/p3_region_cost.cpp` 量（見 `../README.md` 的 P5 分析）
