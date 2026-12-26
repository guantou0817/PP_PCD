# 合成資料（開發期）

開發階段在拿到 WADS 之前，用 `--synthetic N`（`include/point_cloud.hpp` 的 `synthetic_cloud()`，seed 42）做的檢查。
最終報告的數字都來自 WADS（見 `../README.md`），這裡只保留當作開發紀錄。

| 檔案 | 內容 | 產生方式 |
|---|---|---|
| `sched_{200000,1000000}.{csv,log}` | 各設定 × thread 數的 busy / 排程開銷 / barrier 等待（每個 thread 明細在 .log） | `scripts/check_sched.sh` |
| `perf_{200000,1000000}.csv` | T=8 的 cache miss、instructions、cycles | `scripts/perf_cache.sh`（P 核，`perf stat`） |
