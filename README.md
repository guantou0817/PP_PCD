# Parallel Point Cloud Denoising — 專案骨架

可編譯、可執行。P1–P5 與四種濾波都能跑，且已通過兩種一致性測試：
- 平行版 vs C++ 循序版：4 濾波 × 6 設定 × 1/2/4 threads 全部逐點相同（`scripts/test_all.sh`）
- C++ vs 參考論文 Python（`pointcloud_filters.py`）：四種濾波 100% 一致

KD-tree 已換成真正的樹搜尋（`feature/kdtree`，見 `PERSON2_API.md`）；大資料下 CPU KD-tree 與 GPU 暴力法的 label 逐點相同（10 萬、30 萬點驗證過）。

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
| `include/gpu_executor.hpp`、`include/cuda_knn.hpp`、`src/cuda_knn.cu` | P3 | `gpu_denoise()`、`cuda_knn_all()` | Filter + 點雲 → GPU 算全部 kNN → label |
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
  - `INPUT=frame.bin THREADS=8 ./scripts/perf_cache.sh`：perf stat 量 L1/LLC miss（用 `--repeat` 讓濾波主導計數）
  - 兩支腳本都預設 `OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=false`
  - P4/P5 若 runtime 給的 thread 比要求少，會用 stride 接手剩下的分配表（不會漏點），並在 stderr 警告
  - `estimate_workload()`（P5 抽樣）已平行化：各區域獨立抽樣、RNG 種子 = seed + 區域編號，cache 以 prefix sum 預先分段 → 不同 thread 數結果相同
  - `perf` 需要 `kernel.perf_event_paranoid ≤ 1`（實驗機預設是 4）
  - 實驗機 i9-13900KF 是大小核（8P + 16E）：T > 8 時會用到 E-core，λ 與 busy 會受影響，報告要註明
  - P2 的樹搜尋已合併，可以用大資料跑上面兩支腳本

## CUDA 版本（P3，與 OpenMP 比較）
CMake 找得到 nvcc（PATH 或 `/usr/local/cuda/bin/nvcc`）就會自動編入，否則只編 OpenMP 版（`-DUSE_CUDA=OFF` 可關閉）。
```bash
./build/denoise --input frame.bin --filter sor --config GPUf --threads 24 --verify --stats
./scripts/bench_gpu.sh                      # OpenMP P3 (T=1/8/24) vs GPU vs GPUf，輸出 bench_gpu.csv
```
- `GPU`：GPU 暴力法 kNN，fp64、關閉 FMA、計算順序同 CPU → 與循序版逐點相同
- `GPUf`：fp32 選出 k+4 個候選，再用 fp64 重算距離後取前 k 個 → 實測也逐點相同，速度快很多
- GPU 只負責找鄰居；`Filter::compute/decide` 仍在 CPU（OpenMP）上跑，介面不變。GPU 版不用 KD-tree（`t_build = 0`）
- `--stats` 印出 h2d / kernel / d2h / CPU 算值的時間
- 初步結果（合成資料、SOR、RTX 4090 vs i9-13900KF，phase1+phase2 中位數）：

  | n | OpenMP T=1 | OpenMP T=24 | GPU (fp64) | GPUf |
  |---|---|---|---|---|
  | 20k | 0.420 s | 0.028 s | 0.015 s | 0.0016 s |
  | 50k | 2.59 s | 0.188 s | 0.067 s | 0.0042 s |
  | 100k | 10.3 s | 0.861 s | 0.228 s | 0.0064 s |

  兩邊都是 O(n²) 暴力法。RTX 4090 的 fp64 只有 fp32 的 1/64，所以 GPU 與 GPUf 差很多。
  **P2 的 KD-tree 已合併，CPU 現在是 O(n log n)，這張表要重做**；屆時 GPU 端也應換成格點（uniform grid）或樹搜尋才公平。
