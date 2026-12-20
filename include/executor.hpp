#pragma once
// ===================== Person 3ï¼?å¹³è????·è????? =====================
// å°????ä»???¢è¡¨ï¼?parallel_denoise()ï¼?integrate_results() ä½µå?¥å?¶ä¸­ï¼?
// ??????å¹³è??è¨­å????½æ?¯ã??ä¾??????????åº? permï¼????é»??????? chunkï¼?äº¤çµ¦ thread???ï¼?å·®å?¥å?ªå?? ExecutionPlanï¼?
//   P1ï¼?perm = ???å§????åº?ï¼?chunk = n/T ç­????ï¼?static
//   P2ï¼?perm = ???å§????åº?ï¼?chunk = N/2^dï¼?dynamic,1ï¼???? guidedï¼?
//   P3ï¼?perm = KD-tree ???åº?ï¼?chunk = æ¯?æ£µå??æ¨¹ï??dynamic,1
//   P4/P5ï¼???? P3 ??? chunkï¼?ä½???? assign_regions() ??? LPT ??????è¡¨å?·è??
#include <omp.h>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>
#include "filters.hpp"
#include "regions.hpp"

using Chunk = std::pair<int, int>;   // perm è£¡ç?? [begin, end)

// æ¯???? thread ???çµ±è??ï¼?alignas(64) ??¿å?? false sharing
struct alignas(64) ThreadStat {
    double busy = 0;      // ???æ­???????é»??????????ï¼???_iï¼?
    double loop = 0;      // ??´æ®µè¿´å????????ï¼???«å?? runtime ??¿å·¥ä½??????????ï¼?
    long points = 0;
    double knn_time = 0;
    double compute_time = 0;
    double sum = 0, sq_sum = 0;   // SOR/DSOR ç¬¬ä??è¼ªç????¨å?????
};

struct RunResult {
    std::vector<uint8_t> label;      // ä¾????å§?ç·¨è??ï¼?1 ä¿???????0 ??ªé??
    std::vector<ThreadStat> stats;
    std::vector<double> chunk_times;
    std::vector<int> chunk_threads;
    double t_phase1 = 0, t_phase2 = 0;
    double t_global_stats = 0;
    int threads_used = 0;            // runtime å¯¦é??çµ¦ç?? thread ??¸ï????¯è?½å????¼è??æ±????ï¼?
};

// ---------- å¾ªå???????¬ï??æ­?ç¢ºç??æ¡???? C++ ??ºæ??ï¼?----------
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

// ---------- ??·è??è¨???«ï??P1???P5 ??½ç?¨å??ä¸????çµ?æ§????è¿? ----------
struct ExecutionPlan {
    std::vector<int> perm;                    // é»?????????????åº?ï¼????å§????åº???? KD-tree ???åº?ï¼?
    std::vector<Chunk> chunks;                // perm è£¡ç?? [begin, end)
    omp_sched_t schedule = omp_sched_static;  // P1???P3 ??? OpenMP ???ç¨?
    int chunk_size = 1;
    std::vector<std::vector<int>> assignment; // P4/P5ï¼?assignment[t] = thread t ??? chunk ç·¨è??ï¼?ç©? = ä¸????
    std::vector<double> workload;
    const SampleCache* cache = nullptr;       // P5ï¼???½æ¨£é»???? kNN å¿«å??
    // Planning stage timings (milliseconds)
    double t_partition = 0;
    double t_permutation = 0;
    double t_chunks = 0;
    double t_estimate = 0;
    double t_assignment = 0;
};

// ---------- parallel_denoise()ï¼?Algorithm + Scheduling ??? Labels ----------
// integrate_results() ä¸????è¦???¨ç????½å??ï¼?æ¯???? thread ??´æ?¥ä?????å§?ç·¨è??å¯«å?¥å??ä¸???? label ?????????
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

    // ??????ä¸???? chunkï¼???¥é?°å??ï¼????è®?å¿«å??ï¼???? ç®???? ???ï¼???®é??æ®µï????´æ?¥å?¤æ??
    auto process_chunk = [&](int c, ThreadStat& st, int* idx, double* dist) {
        const double c0 = omp_get_wtime();
        for (int p = plan.chunks[c].first; p < plan.chunks[c].second; ++p) {
            const int i = plan.perm[p];
            const double* d = plan.cache ? plan.cache->get(i) : nullptr;

            if (!d) {
                const double kt = omp_get_wtime();
                s.knn(i, k, idx, dist);
                st.knn_time += omp_get_wtime() - kt;
                d = dist;
            }

            const double ct = omp_get_wtime();
            const double v = f.compute(i, d);
            st.compute_time += omp_get_wtime() - ct;
            value[i] = v;
            if (two_phase) { st.sum += v; st.sq_sum += v * v; }   // ??½æ¨£é»?ä¹?è¦?ç®???²çµ±è¨?
            else res.label[i] = f.decide(i, v, 0.0);              // ä¾????å§?ç·¨è??å¯«å?¥ï??ä¸??????????
        }
        const double elapsed = omp_get_wtime() - c0;
        st.busy += elapsed;
        st.points += plan.chunks[c].second - plan.chunks[c].first;

        res.chunk_times[c] = elapsed;
        res.chunk_threads[c] = omp_get_thread_num();
    };

    // ===== ç¬¬ä??è¼? =====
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
            // ???å¸? nth == assignment.size()ï¼?æ¯???? thread ??ªå????ªå·±???ä»½ï??
            // ??? runtime çµ¦ç?? thread æ¯?è¼?å°?ï¼???? stride ???å¤???ºä???????????è¡¨æ?¥æ??ï¼???¿å??æ¼?é»?
            for (int t = tid; t < (int)plan.assignment.size(); t += nth)
                for (int c : plan.assignment[t]) process_chunk(c, st, idx.data(), dist.data());
        } else {
            #pragma omp for schedule(runtime) nowait
            for (int c = 0; c < num_chunks; ++c) process_chunk(c, st, idx.data(), dist.data());
        }
        st.loop = omp_get_wtime() - loop0;   // ä¸???«ç??å¾? barrier
    }
    res.t_phase1 = omp_get_wtime() - t0;

    // ===== ç¬¬ä??è¼ªï??SOR/DSOR ??¨å?¨å?????æª»å?¤æ?? =====
    if (two_phase) {
        // Global Statistics & Threshold
        const double tg0 = omp_get_wtime();

        double sum = 0, sq = 0;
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

// ---------- ???è¨­å????? perm ??? chunk ----------
inline std::vector<int> identity_perm(int n) {
    std::vector<int> p(n); std::iota(p.begin(), p.end(), 0); return p;
}
// ??? [0, n) å¹³å???????? m æ®?
inline std::vector<Chunk> equal_chunks(int n, int m) {
    std::vector<Chunk> c;
    for (int j = 0; j < m; ++j) c.emplace_back((long)n * j / m, (long)n * (j + 1) / m);
    return c;
}
