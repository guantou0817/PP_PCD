#pragma once
// ===================== Person 3：GPU 版執行器（config = GPU / GPUf）=====================
// 第一輪：GPU 一次算出全部點的 kNN 距離 → CPU（OpenMP）用 Filter::compute 算值
// 第二輪：依原始編號循序加總（與 run_sequential 相同順序，門檻逐位元相同）→ OpenMP 判斷
// Filter 介面不變；GPU 只負責「找鄰居」這個最貴的部分。
#include <omp.h>
#include <stdexcept>
#include <vector>
#include "executor.hpp"
#ifdef USE_CUDA
#include "cuda_knn.hpp"
#endif

struct GpuRunInfo {
    double h2d = 0, kernel = 0, d2h = 0, values = 0;   // 秒
};

inline bool is_gpu_config(const std::string& c) { return c == "GPU" || c == "GPUf"; }

inline RunResult gpu_denoise(const Filter& f, const PointCloud& pc, bool fp64, int threads,
                             GpuRunInfo* info) {
#ifndef USE_CUDA
    (void)f; (void)pc; (void)fp64; (void)threads; (void)info;
    throw std::runtime_error("this build has no CUDA support (configure with a CUDA compiler)");
#else
    const int n = pc.size(), k = f.k();
    RunResult res;
    res.label.assign(n, 0);
    res.stats.assign(threads, ThreadStat{});
    res.threads_used = threads;
    std::vector<double> dist((size_t)n * k), value(n);

    const double t0 = omp_get_wtime();
    GpuKnnTiming tm;
    cuda_knn_all(pc.x.data(), pc.y.data(), pc.z.data(), n, k, fp64, dist.data(), &tm);
    const double t1 = omp_get_wtime();
    const bool two_phase = f.needs_global_stats();
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < n; ++i) {
        value[i] = f.compute(i, &dist[(size_t)i * k]);
        if (!two_phase) res.label[i] = f.decide(i, value[i], 0.0);
    }
    res.t_phase1 = omp_get_wtime() - t0;
    if (info) { info->h2d = tm.h2d; info->kernel = tm.kernel; info->d2h = tm.d2h; info->values = omp_get_wtime() - t1; }

    if (two_phase) {
        const double t2 = omp_get_wtime();
        double sum = 0, sq = 0;
        for (int i = 0; i < n; ++i) { sum += value[i]; sq += value[i] * value[i]; }
        const double thr = f.global_threshold(sum, sq, n);
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int i = 0; i < n; ++i) res.label[i] = f.decide(i, value[i], thr);
        res.t_phase2 = omp_get_wtime() - t2;
    }
    return res;
#endif
}
