# Parallel Point Cloud Denoising — 專案骨架

可編譯、可執行。P1–P5 與四種濾波都能跑，且已通過兩種一致性測試：
- 平行版 vs C++ 循序版：4 濾波 × 6 設定 × 1/2/4 threads 全部逐點相同（`scripts/test_all.sh`）
- C++ vs 參考論文 Python（`pointcloud_filters.py`）：四種濾波 100% 一致

KD-tree 已換成真正的樹搜尋（`feature/kdtree`，見 `PERSON2_API.md`）。

## 建置與測試
```bash
cmake -S . -B build && cmake --build build
./scripts/test_all.sh                                   # 平行 vs 循序
./build/denoise --input frame.bin --filter sor --config P3 --threads 8 --out ours.label --header
python scripts/make_oracle.py --repo <參考repo> --frames "data/*.bin" --out oracle/
python scripts/compare_labels.py ours.label oracle/frame_sor.label
```

## 模組與負責人

| 檔案 | 負責 | 介面 | 輸入 → 輸出 |
|---|---|---|---|
| `include/point_cloud.hpp` | P1 | `load_bin()` | .bin → `PointCloud`（去重複、保留原始順序） |
| `include/filters.hpp` | P1 | `Filter::compute()` / `decide()` / `global_threshold()` | 單點 kNN 距離 → 值 → 0/1 |
| `scripts/make_oracle.py`、`compare_labels.py` | P1 | — | WADS frame → 標準答案；逐點比對 |
| `include/kdtree.hpp` | P2 | `KDTree(pc)`、`knn()`、`knn_count<COUNT>()`、`perm()`、`subtree_ranges(d)` | 點雲 → 樹；點 → kNN；樹 → KD 順序與子樹 |
| `include/regions.hpp` | P2 | `partition_regions()`、`estimate_workload()`、`assign_regions()` | 樹 → 區域 → W_j → 各 thread 的區域清單 |
| `include/executor.hpp` | P3 | `parallel_denoise()`、`run_sequential()` | Filter + 搜尋 + 計畫 → label 陣列與 thread 統計 |
| `include/plans.hpp` | P3 | `make_plan()` | "P1".."P5" → `ExecutionPlan` |
| `src/main.cpp` | P3 | CLI | 參數 → 一行 CSV |
| benchmark / 分析腳本 | P1 | 讀 CSV | 中位數、S_T、E_T、λ、圖表 |

## 資料流
```
.bin ─load_bin()─► PointCloud ─KDTree()─► tree
                                            │ perm(), subtree_ranges(d)
                                            ▼
                         partition_regions() ─► Region[M]
                                            │
                         estimate_workload() ─► W[M]  (+ SampleCache，P5)
                                            │
                            assign_regions() ─► assignment[T]
                                            ▼
              make_plan("Px") ─► ExecutionPlan{perm, chunks, schedule, assignment, cache}
                                            ▼
     parallel_denoise(Filter, tree, plan) ─► label[n]（依原始編號）+ ThreadStat[T]
                                            ▼
                                      main 輸出 CSV ─► benchmark 腳本
```

## 關鍵約定（改之前三人要先講好）
1. **點的編號 = 去重複後的原始掃描順序**。label、oracle、比對都用這個編號。
2. **`knn()` 回傳 k 個點（含自己），距離由近到遠，double，單位是距離不是平方。**
3. **Filter 只處理單點**，不能自己寫 for 迴圈；迴圈與排程是 P3 的事。
4. **KD-tree 建好後唯讀**，所有 thread 共用，不加鎖。
5. **`perm()` 中同一棵子樹的點是連續一段**；`subtree_ranges(d)` 回傳 perm 裡的 [begin, end)。
6. **抽樣點的 kNN 存在 `SampleCache`**：濾波時直接讀快取，但仍照常算統計與判斷。
7. CSV 欄位：`filter,config,threads,n,regions,t_build,t_plan,t_phase1,t_phase2,lambda,sched_overhead,kept,mismatch`

## 各自的 TODO
- **P1**：用真正的 WADS 資料跑 `make_oracle.py`；寫 benchmark 腳本（warm-up 1 次 + 10 次取中位數）與畫圖。
- **P2**：`KDTree::knn_count` 換成樹搜尋（含回溯剪枝），`COUNT` 時累加 `visits`；確認 `max_depth()` 與 leaf size。
- **P3**：用大資料確認 busy time 與排程開銷合理；設定 `OMP_PROC_BIND=close OMP_PLACES=cores`；`perf stat` 量 cache miss。
  - `./denoise ... --stats`：stderr 印每個 thread 的 busy / 排程開銷 / barrier 等待、綁定設定、`points_ok`
  - `INPUT=frame.bin ./scripts/check_sched.sh`：各設定 × thread 數跑一遍，明細在 `sched_stats.log`
  - `INPUT=frame.bin CPUS=0-15 THREADS=8 ./scripts/perf_cache.sh`：perf stat 量 L1/LLC miss（用 `--repeat` 讓濾波主導計數）
    - 預設 `OMP_WAIT_POLICY=passive`：做完的 thread 睡覺而不空轉，否則 spin-wait 會灌水 cycles 與 IPC
    - 大小核機器要用 `CPUS` 鎖在同一種核心（實驗機 P 核 = CPU 0–15，適用 T ≤ 8）：不鎖的話 perf 的 `cpu_atom` 計數會出現沒有對應 CPU 時間的假數字；E 核也不支援 L1 miss 事件，miss 率只用 P 核計數
    - 比較請看 **LLC miss 絕對次數**，不要看 LLC miss%：KD 順序讓走到 LLC 的存取大幅減少，分母變小，miss% 反而看起來變高
    - 合成資料結果在 `results/perf_*.csv`（100 萬點、T=8：KD 順序 LLC miss 少 5–11 倍、IPC 1.37 → 2.44、cycles 少 44%）
  - 兩支腳本都預設 `OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=false`
  - P4/P5 若 runtime 給的 thread 比要求少，會用 stride 接手剩下的分配表（不會漏點），並在 stderr 警告
  - `estimate_workload()`（P5 抽樣）已平行化（P2 版本：先循序抽樣並配置 cache，再平行查 kNN）→ 不同 thread 數結果相同
  - `perf` 需要 `kernel.perf_event_paranoid ≤ 1`（實驗機預設是 4）
  - 實驗機 i9-13900KF 是大小核（8P + 16E）：T > 8 時會用到 E-core，λ 與 busy 會受影響，報告要註明
  - P2 的樹搜尋已合併，可以用大資料跑上面兩支腳本
  - 建樹平行化（`KDTree(pc, leaf, threads, mode)`，CLI `--build seq|task|par`，預設 `par`）
    - `task`：左右子樹各一個 OpenMP task（子樹 < 16384 點不再開 task）；節點依前序編號預先配置 → 樹與 `seq` 逐位元相同
    - `par`：`task` + 子樹 ≥ 65536 點時中位數選取也平行（Floyd–Rivest 概念）：固定 seed 隨機抽 4096 點，取 50% ± 2% 兩個 pivot →
      每個 thread 掃一段做三分（< p_lo / 中間 / > p_hi）→ prefix sum 寫入暫存再拷回 → 中位數在中間段就只對那段（約 4%）做 `nth_element`，否則退回整段 `nth_element`
    - `par` 的 perm 內部順序與 `seq` 不同（仍是合法中位數切分），但同一 mode 任何 thread 數建出的樹相同；kNN 結果與濾波 label 三種 mode 都相同（100 萬點四種濾波驗證過）
    - pivot 間距：±1% 抽樣誤差（σ≈0.8%）下約 20% 會退回、±2% 約 1%、±3% 為 0 但中間段變大 → 預設 ±2%
    - 建樹時間（合成資料，7–9 次中位數，ms）：

      | n | seq | task T=8 | task T=24 | par T=8 | par T=24 |
      |---|---|---|---|---|---|
      | 20 萬 | 24.4 | 7.6 | 6.1 | 6.3 | 4.4 |
      | 100 萬 | 150 | 42.5 | 27.0 | 27.8 | 14.0（10.3×） |
      | 400 萬 | 778 | 173 | 120 | 166 | 73.4（10.6×） |

      `task` 的上限來自頂層循序 `nth_element`（關鍵路徑約 2N）；`par` 把頂層的線性掃描也平行，關鍵路徑剩抽樣 + 中間段。樹的形狀不影響濾波時間（phase1 相同）

