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
| `scripts/reference.py`、`verify.py` | P1 | — | 不需參考 repo 的標準答案；逐點比對 + 邊界 margin + 雪點 precision/recall |
| `scripts/bench.py` | P1 | 呼叫 `denoise` | seq + P1–P5 × filters × threads × frames，warm-up 1 + 10 次 → 原始 CSV |
| `scripts/analyze.py` | P1 | 讀 CSV | 中位數、S_T、E_T、λ、排程開銷、前處理占比、圖表 |
| `scripts/gen_synthetic.py` | P1 | — | 類 LiDAR 合成掃描（含雪點與 WADS 格式 label） |
| `include/kdtree.hpp` | P2 | `KDTree(pc)`、`knn()`、`knn_count<COUNT>()`、`perm()`、`subtree_ranges(d)` | 點雲 → 樹；點 → kNN；樹 → KD 順序與子樹 |
| `include/regions.hpp` | P2 | `partition_regions()`、`estimate_workload()`、`assign_regions()` | 樹 → 區域 → W_j → 各 thread 的區域清單 |
| `include/executor.hpp` | P3 | `parallel_denoise()`、`run_sequential()` | Filter + 搜尋 + 計畫 → label 陣列與 thread 統計 |
| `include/plans.hpp` | P3 | `make_plan()` | "P1".."P5" → `ExecutionPlan` |
| `src/main.cpp` | P3 | CLI | 參數 → 一行 CSV |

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

## Person 1：benchmark 與驗證流程

```bash
# 0. 循序基準：--config seq = 1 thread、循序建樹、run_sequential()（speedup 的分母 τ_seq）
./build/denoise --input frame.bin --filter sor --config seq --header

# 1. 跑實驗（只用標準函式庫，工作站可直接跑；可中斷後重跑，已完成的組合會跳過）
#    課程工作站：run 最多 6 個 thread，要用 --launcher
python3 scripts/bench.py --frames "data/wads/*.bin" --threads 1 2 4 6     --launcher "run -c {T} --" --verify --dump-labels out/labels --out results/raw.csv

# 2. 逐點比對 Python 標準答案（需要 numpy/scipy；工作站沒有，就把 out/labels 抓回自己電腦跑）
python scripts/verify.py --frames "data/wads/*.bin" --labels-dir out/labels --wads-labels

# 3. 表格與圖
python scripts/analyze.py results/raw.csv --outdir results/
```

- 標準答案：`scripts/reference.py` 不需要 clone 參考 repo；`--check-repo <路徑>` 可再逐點確認與原始函式相同。
  `make_oracle.py` 仍可用，兩者輸出相同。
- **DROR/DSOR 的 range 用 float32 算**（`range_xy_f32` / `range_xyz_f32`）：參考程式是 `np.linalg.norm(float32)`，
  用 double 算的話，剛好落在門檻上的點會判斷不同。CMake 加了 `-ffp-contract=off`，避免 FMA 改變捨入。
- `load_bin` 去重時把 -0.0 視為 0.0（np.unique 以數值比較）。
- `verify.py` 把「相對 margin < 1e-9」的不一致標成 `BOUNDARY`（浮點加總順序造成），其餘才是 `FAIL`。
- 課程工作站：在登入節點用 `-march=native` 編譯會在計算節點 Illegal instruction（CPU 不同），目前 CMake 沒加，不要加。

## 各自的 TODO
- **P1**：~~benchmark 腳本與畫圖~~（`bench.py` / `analyze.py`）；取得 WADS 放上工作站，跑標準答案與完整實驗。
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

  - 敏感度實驗（本地 i9 只用 P 核 `taskset -c 0-15`、T=8、WADS 序列 11/15/30 各 5 個 frame × 4 濾波，結果在 `results/sensitivity/`）
    - 區域數：`--regions-per-thread R`（M = 不小於 R×T 的 2 的次方，預設 16）。P3 的 λ 從 R=1 的 1.156 → R=16 的 1.024 → R=128 的 1.002；
      總時間 R=1→16 少 7%，R>16 只再快 0.4%，排程開銷最多 8 µs（< 0.1%）→ 16T 在轉折點。P4/P5 任何 M 下 λ 都 ≥ 1.05
    - P5 抽樣比例 `--sample`（0.5%–20%）：λ 都約 1.07、總時間不變（抽樣點的 kNN 會被快取重用，只是把工作從 phase1 搬到 plan）
      → 抽多一點也不會更平衡：誤差主要來自成本模型（走過的節點數 ≠ 實際時間）與執行期變化，而不是樣本數（見下方「P5 與資料特性」）
  - WADS 實測 cache miss（`results/perf_wads/`，序列 11、T=8、P 核；1.85M 點用 `merge_frames.py --counts 16` 產生，和 `results/scal_wads11` 同一個點雲）

    | 點數 | 設定 | cycles | IPC | L1 miss% | LLC misses |
    |---|---|---|---|---|---|
    | 116k | P2 | 13.8 G | 2.49 | 4.66 | 34.9 K |
    | 116k | P3 | 12.5 G | 2.75 | 1.65 | 41.5 K |
    | 1.85M | P2 | 48.8 G | 1.86 | 11.04 | 15.3 M |
    | 1.85M | P3 | 38.5 G | 2.35 | 6.38 | 7.6 M |

    116k 點時整個點雲和樹都在 LLC 內，LLC miss 都很少，KD 順序的好處只在 L1（4.7% → 1.7%）；
    1.85M 點時資料超出快取，P2（原始順序切小塊、dynamic 打散給各 thread）的 LLC miss 是 P3 的 2 倍、cycles 多 27% → 點數越大 P2 掉越多、P3 不受影響。
    計數包含讀檔與建樹（各設定相同），差異來自濾波階段
  - 本地 i9（只用 P 核）同一份 WADS 資料的完整 benchmark：`results/local_wads/`（序列 11/15/30 各 5 個 frame、T=1/2/4/6/8），
    可和工作站 `results/round1_t8_wads11/` 對照（序列 11 是同樣 5 個 frame）
  - 各階段時間（T=8，4 濾波平均，ms；phase1 拆成「實際工作 = phase1/λ」與「不平衡損失 = phase1 − 實際工作」）

    | 資料 | 設定 | 建樹 | 規劃 | phase1 實際工作 | phase1 不平衡 | 總計 | 加速 |
    |---|---|---|---|---|---|---|---|
    | 工作站 WADS 12 萬點 | seq | 15.80 | 0 | 98.87 | 0 | 114.67 | 1.00 |
    | | P1 | 8.19 | 0.08 | 18.19 | 5.19 | 31.71 | 3.62 |
    | | P2 | 8.15 | 0.07 | 17.62 | 0.43 | 26.31 | 4.36 |
    | | P3 | 8.15 | 0.03 | 15.42 | 0.40 | 24.04 | 4.77 |
    | | P4 | 8.16 | 0.05 | 16.35 | 3.78 | 28.39 | 4.04 |
    | | P5 | 8.08 | 1.94 | 15.67 | 3.66 | 29.39 | 3.90 |
    | 工作站 合併 185 萬點 | seq | 472 | 0 | 2502 | 0 | 2974 | 1.00 |
    | | P1 | 264 | 1 | 474 | 90 | 829 | 3.59 |
    | | P2 | 263 | 1 | 677 | 12 | 954 | 3.12 |
    | | P3 | 262 | 1 | 324 | 12 | 599 | 4.97 |
    | | P4 | 262 | 1 | 323 | 83 | 670 | 4.44 |
    | | P5 | 261 | 26 | 331 | 70 | 689 | 4.32 |

    來源：`results/round1_t8_wads11/`、`results/scal_wads11/`（加速為各 frame 總時間平均之比，和 P1 用幾何平均的表略有差異）。
    P1 / P4 / P5 損失在「不平衡」（事先分配）；P2 損失在「實際工作變多」（原始順序切小塊再打散，快取局部性變差，185 萬點時是 P3 的 2 倍）；
    P3 兩種損失都最小。P5 的實際工作最少是因為抽樣點的 kNN 在規劃階段算過、濾波時重用。建樹在 P3 總時間占 34%（12 萬點）到 44%（185 萬點），是剩下最大的瓶頸
  - P5 與資料特性（`src/p3_region_cost.cpp`：T=8、M=128，單 thread 實測每個區域的 kNN 時間，和 P4/P5 的估計比對，並用實測時間模擬各分配方式的 λ，不含執行期干擾）

    | 資料 | 區域時間 CV | 估計與實際的相關：P4 / P5 | 模擬 λ：P4 LPT | P5 LPT | 動態（P3） | 完美估計 LPT |
    |---|---|---|---|---|---|---|
    | WADS 11 單一 frame | 0.17 | 0.06 / 0.79 | 1.045 | 1.039 | 1.024 | 1.001 |
    | WADS 15 單一 frame | 0.17 | −0.01 / 0.86 | 1.040 | 1.034 | 1.022 | 1.005 |
    | WADS 30 單一 frame | 0.16 | 0.08 / 0.87 | 1.067 | 1.043 | 1.024 | 1.002 |
    | WADS 合併 185 萬點 | 0.26 | −0.04 / 0.97 | 1.124 | 1.021 | 1.019 | 1.002 |
    | 合成 20 萬點 | 0.38 | −0.02 / 0.99 | 1.111 | 1.020 | 1.009 | 1.001 |

    - WADS 單一 frame 各區域計算量差異小（CV≈0.16），P4 不估計也只有 λ≈1.04，P5 可改善的空間很小；
      每個區域只有約 900 點，抽樣點少，P5 的估計相關只有 0.79–0.87
    - 點雲變大、差異變大時（185 萬點、合成資料），P5 的估計相關到 0.97–0.99，λ 從 P4 的 1.11–1.12 降到 1.02，和動態分配打平
    - 理想情況下 P5 最多和動態分配打平；實際還要付規劃成本（WADS 12 萬點 0.8–1.9 ms，占總時間約 6%）與執行期干擾
      （本地 λ 從模擬的 1.04 變成實測 1.07，工作站有干擾時到 1.24–1.30）→ 在共享記憶體上 P3 較佳
  - 建樹的冷啟動成本（`src/p3_build_cold.cpp`，本地 i9 只用 P 核，5 次中位數）

    | 點數 | 情況 | 循序建樹 | 平行建樹 T=8 | 建樹加速 |
    |---|---|---|---|---|
    | 185 萬 | 程式剛啟動（benchmark 目前的量法） | 320.8 ms | 135.3 ms | 2.4× |
    | 185 萬 | 先執行一次空的平行區域（暖機） | 239.2 ms | 51.9 ms | 4.6× |
    | 12 萬 | 程式剛啟動 | 11.9 ms | 4.6 ms | 2.6× |
    | 12 萬 | 暖機 | 10.4 ms | 3.0 ms | 3.5× |

    - 程式第一次進入 OpenMP 平行區域之前，建樹（含循序模式）會多花約 15%（12 萬點）到 34%（185 萬點）的時間（user time 增加，不是 page fault、thread 綁定或記憶體配置；
      先 spin 或 sleep 沒有用，只有先跑過一次平行區域才會消失）。確切原因還沒找到
    - 每個設定都付一樣的成本，P1–P5 的比較不受影響；但建樹時間和整體加速被低估。實際 LiDAR 程式一直在跑，只有第一個 frame 會付
    - 工作站上的建樹加速是 1.8×（冷啟動，本地冷啟動是 2.4×），暖機後會變多少要在工作站上量，不能直接套用本地的 4.6×
    - 是否在 `main.cpp` 計時前加暖機要三人討論：加了要重跑所有實驗，不加則報告要註明建樹時間含冷啟動成本
