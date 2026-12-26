#pragma once
// ===================== Person 3：平行執行器 =====================
// 對應介面表：parallel_denoise()（integrate_results() 併入其中）
// 所有平行設定都是「依某個順序 perm，把點切成 chunk，交給 thread」，差別只在 ExecutionPlan：
//   P1：perm = 原始順序，chunk = n/T 等分，static
//   P2：perm = 原始順序，chunk = N/2^d，dynamic,1（或 guided）
//   P3：perm = KD-tree 順序，chunk = 每棵子樹，dynamic,1
//   P4/P5：同 P3 的 chunk，但照 assign_regions() 的 LPT 分配表執行
#include <omp.h>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>
#include "filters.hpp"
#include "regions.hpp"

using Chunk = std::pair<int, int>;   // perm 裡的 [begin, end)

// 每個 thread 的統計；alignas(64) 避免 false sharing
struct alignas(64) ThreadStat {
    double busy = 0;      // 真正處理點的時間（τ_i）
    double loop = 0;      // 整段迴圈時間（含向 runtime 拿工作的時間）
    long points = 0;
    double knn_time = 0;
    double compute_time = 0;
    double sum = 0, sq_sum = 0;   // SOR/DSOR 第一輪的部分和
};

struct RunResult {
    std::vector<uint8_t> label;      // 依原始編號：1 保留、0 刪除
    std::vector<ThreadStat> stats;
    std::vector<double> chunk_times;
    std::vector<int> chunk_threads;
    double t_phase1 = 0, t_phase2 = 0;
    double t_global_stats = 0;
    int threads_used = 0;            // runtime 實際給的 thread 數（可能少於要求的）
};

// ---------- 循序版本（正確答案的 C++ 基準）----------
inline std::vector<uint8_t> run_sequential(const Filter& f, const NeighborSearch& s, int n) {
    const int k = f.k();
    std::vector<int> idx(k); std::vector<double> dist(k);
    std::vector<double> value(n);
    std::vector<uint8_t> label(n);
    double sum = 0, sq = 0;
    for (int i = 0; i < n; ++i) {
        s.knn(i, k, idx.data(), dist.data());
        value[i] = f.compute(i, dist.data());
        sum += value[i]; sq += value[i] * value[i];
    }
    double thr = f.needs_global_stats() ? f.global_threshold(sum, sq, n) : 0.0;
    for (int i = 0; i < n; ++i) label[i] = f.decide(i, value[i], thr);
    return label;
}

// ---------- 執行計畫：P1–P5 都用同一個結構描述 ----------
struct ExecutionPlan {
    std::vector<int> perm;                    // 點的處理順序（原始順序或 KD-tree 順序）
    std::vector<Chunk> chunks;                // perm 裡的 [begin, end)
    omp_sched_t schedule = omp_sched_static;  // P1–P3 用 OpenMP 排程
    int chunk_size = 1;
    std::vector<std::vector<int>> assignment; // P4/P5：assignment[t] = thread t 的 chunk 編號；空 = 不用
    std::vector<double> workload;
    bool profile = false;                     // true：逐點量 kNN / compute 時間（--profile，會讓第一輪慢約 5%）
    const SampleCache* cache = nullptr;       // P5：抽樣點的 kNN 快取
    // Planning stage timings (milliseconds)
    double t_partition = 0;
    double t_permutation = 0;
    double t_chunks = 0;
    double t_estimate = 0;
    double t_assignment = 0;
};

// ---------- parallel_denoise()：Algorithm + Scheduling → Labels ----------
// integrate_results() 不需要獨立函式：每個 thread 直接依原始編號寫入同一個 label 陣列。
inline RunResult parallel_denoise(const Filter& f, const NeighborSearch& s, int n,
                                  const ExecutionPlan& plan, int threads) {
    RunResult res;
    res.label.assign(n, 0);
    res.stats.assign(threads, ThreadStat{});
    std::vector<double> value(n);
    const int k = f.k();
    const bool two_phase = f.needs_global_stats();
    const int num_chunks = static_cast<int>(plan.chunks.size());
    res.chunk_times.assign(num_chunks, 0.0);
    res.chunk_threads.assign(num_chunks, -1);
    const bool use_assign = !plan.assignment.empty();
    omp_set_schedule(plan.schedule, plan.chunk_size);

    // 處理一個 chunk：查鄰居（或讀快取）→ 算值 →（單階段）直接判斷
    auto process_chunk = [&](int c, ThreadStat& st, int* idx, double* dist) {
        const double c0 = omp_get_wtime();
        for (int p = plan.chunks[c].first; p < plan.chunks[c].second; ++p) {
            const int i = plan.perm[p];
            const double* d = plan.cache ? plan.cache->get(i) : nullptr;

            double v;
            if (plan.profile) {
                if (!d) {
                    const double kt = omp_get_wtime();
                    s.knn(i, k, idx, dist);
                    st.knn_time += omp_get_wtime() - kt;
                    d = dist;
                }
                const double ct = omp_get_wtime();
                v = f.compute(i, d);
                st.compute_time += omp_get_wtime() - ct;
            } else {
                if (!d) { s.knn(i, k, idx, dist); d = dist; }
                v = f.compute(i, d);
            }
            value[i] = v;
            if (two_phase) { st.sum += v; st.sq_sum += v * v; }   // 抽樣點也要算進統計
            else res.label[i] = f.decide(i, v, 0.0);              // 依原始編號寫入，不需加鎖
        }
        const double elapsed = omp_get_wtime() - c0;
        st.busy += elapsed;                                        // 只累加處理點的時間
        st.points += plan.chunks[c].second - plan.chunks[c].first;

        res.chunk_times[c] = elapsed;
        res.chunk_threads[c] = omp_get_thread_num();
    };

    // ===== 第一輪 =====
    const double t0 = omp_get_wtime();
    #pragma omp parallel num_threads(threads)
    {
        const int tid = omp_get_thread_num();
        const int nth = omp_get_num_threads();
        #pragma omp single nowait
        res.threads_used = nth;
        ThreadStat& st = res.stats[tid];
        std::vector<int> idx(k); std::vector<double> dist(k);
        const double loop0 = omp_get_wtime();
        if (use_assign) {
            // 通常 nth == assignment.size()，每個 thread 只做自己那份；
            // 若 runtime 給的 thread 比較少，用 stride 把多出來的分配表接手，避免漏點
            for (int t = tid; t < (int)plan.assignment.size(); t += nth)
                for (int c : plan.assignment[t]) process_chunk(c, st, idx.data(), dist.data());
        } else {
            #pragma omp for schedule(runtime) nowait
            for (int c = 0; c < num_chunks; ++c) process_chunk(c, st, idx.data(), dist.data());
        }
        st.loop = omp_get_wtime() - loop0;   // 不含等待 barrier
    }
    res.t_phase1 = omp_get_wtime() - t0;

    // ===== 第二輪：SOR/DSOR 用全域門檻判斷 =====
    if (two_phase) {
        // Global Statistics & Threshold
        const double tg0 = omp_get_wtime();

        double sum = 0, sq = 0;   // 依 thread 編號合併，結果可重現
        for (const auto& st : res.stats) {
            sum += st.sum;
            sq += st.sq_sum;
        }

        const double thr = f.global_threshold(sum, sq, n);

        res.t_global_stats = omp_get_wtime() - tg0;

        // Phase 2: Label Generation
        const double t1 = omp_get_wtime();

        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int i = 0; i < n; ++i)
            res.label[i] = f.decide(i, value[i], thr);

        res.t_phase2 = omp_get_wtime() - t1;
    }
    return res;
}

// ---------- 各設定的 perm 與 chunk ----------
inline std::vector<int> identity_perm(int n) {
    std::vector<int> p(n); std::iota(p.begin(), p.end(), 0); return p;
}
// 把 [0, n) 平均切成 m 段
inline std::vector<Chunk> equal_chunks(int n, int m) {
    std::vector<Chunk> c;
    for (int j = 0; j < m; ++j) c.emplace_back((long)n * j / m, (long)n * (j + 1) / m);
    return c;
}
