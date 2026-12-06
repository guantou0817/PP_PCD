// ===== 執行檔：一種濾波 × 一種設定 → 一行 CSV（Person 1 的 benchmark 腳本呼叫它）=====
// ./denoise --input frame.bin  --filter sor --config P3 --threads 8 [--out x.label] [--verify] [--header]
// ./denoise --synthetic 20000  --filter dsor --config P5 --threads 2 --verify
//   --stats      ：在 stderr 印出每個 thread 的 busy / 排程開銷 / barrier 等待，以及 thread 綁定設定
//   --repeat R   ：濾波重跑 R 次（給 perf stat 用，讓濾波主導計數）；CSV 報最後一次
//   --config GPU / GPUf：CUDA 版（GPU 算全部點的 kNN；GPU = fp64 逐點一致，GPUf = fp32 選鄰居 + fp64 重算）
//                        GPU 不用 KD-tree，t_build = 0；--threads 只影響 CPU 端算值/判斷
#include <omp.h>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <memory>
#include "gpu_executor.hpp"
#include "plans.hpp"

int main(int argc, char** argv) {
    std::string input, filter_name = "sor", config = "P1", out;
    int threads = omp_get_max_threads(), synthetic = 0, repeat = 1;
    double sample_ratio = 0.02;
    bool verify = false, header = false, stats = false;
    for (int a = 1; a < argc; ++a) {
        std::string k = argv[a];
        auto next = [&]() { return std::string(argv[++a]); };
        if (k == "--input") input = next();
        else if (k == "--synthetic") synthetic = std::stoi(next());
        else if (k == "--filter") filter_name = next();
        else if (k == "--config") config = next();
        else if (k == "--threads") threads = std::stoi(next());
        else if (k == "--sample") sample_ratio = std::stod(next());
        else if (k == "--out") out = next();
        else if (k == "--verify") verify = true;
        else if (k == "--header") header = true;
        else if (k == "--stats") stats = true;
        else if (k == "--repeat") repeat = std::max(1, std::stoi(next()));
    }
    // ---- Person 1：讀資料 ----
    PointCloud pc = synthetic > 0 ? synthetic_cloud(synthetic) : load_bin(input);
    const int n = pc.size();
    auto filter = make_filter(filter_name, pc);

    const bool gpu = is_gpu_config(config);
    char gpu_name[256] = "";
    if (gpu) {
#ifdef USE_CUDA
        if (!cuda_init(gpu_name, sizeof gpu_name)) { std::fprintf(stderr, "no CUDA device\n"); return 1; }
#endif
    }

    // ---- Person 2：建樹（循序，Amdahl 瓶頸）；GPU 版不需要樹，只有 --verify 時才建 ----
    double t = omp_get_wtime();
    std::unique_ptr<KDTree> tree;
    if (!gpu || verify) tree = std::make_unique<KDTree>(pc, 16);   // leaf size 16
    const double t_build = gpu ? 0.0 : omp_get_wtime() - t;

    // ---- Person 2 + 3：分區、估計、分配 → 執行計畫 ----
    SampleCache cache;
    ExecutionPlan plan;
    t = omp_get_wtime();
    if (!gpu) plan = make_plan(config, *tree, n, threads, *filter, sample_ratio, cache);
    const double t_plan = omp_get_wtime() - t;

    // ---- Person 3：平行濾波 ----
    RunResult r;
    GpuRunInfo ginfo;
    for (int rep = 0; rep < repeat; ++rep)
        r = gpu ? gpu_denoise(*filter, pc, config == "GPU", threads, &ginfo)
                : parallel_denoise(*filter, *tree, n, plan, threads);

    // ---- 指標 ----
    const int T = r.threads_used > 0 ? r.threads_used : threads;   // 用實際 thread 數算平均
    double max_busy = 0, sum_busy = 0, sum_overhead = 0;
    for (int t = 0; t < T; ++t) {
        const auto& st = r.stats[t];
        max_busy = std::max(max_busy, st.busy);
        sum_busy += st.busy;
        sum_overhead += st.loop - st.busy;
    }
    const double lambda = sum_busy > 0 ? max_busy / (sum_busy / T) : 1.0;

    if (r.threads_used != threads)
        std::fprintf(stderr, "WARNING: requested %d threads, runtime gave %d\n", threads, r.threads_used);
    if (stats && gpu) {
        std::fprintf(stderr, "# %s %s gpu=\"%s\" n=%d  cpu_threads=%d\n", filter->name().c_str(),
                     config.c_str(), gpu_name, n, threads);
        std::fprintf(stderr, "#   h2d=%.6f  kernel=%.6f  d2h=%.6f  values(cpu)=%.6f  phase1=%.6f  phase2=%.6f\n",
                     ginfo.h2d, ginfo.kernel, ginfo.d2h, ginfo.values, r.t_phase1, r.t_phase2);
    } else if (stats) {
        // phase1 時間 = busy（處理點）+ 排程開銷（向 runtime 拿 chunk）+ barrier 等待（做完等別人）
        static const char* bind_name[] = {"false", "true", "master", "close", "spread"};
        const int b = (int)omp_get_proc_bind();
        std::fprintf(stderr, "# %s %s T=%d n=%d  proc_bind=%s places=%d\n", filter->name().c_str(),
                     config.c_str(), T, n, (b >= 0 && b <= 4) ? bind_name[b] : "?", omp_get_num_places());
        std::fprintf(stderr, "#   tid       busy   overhead    barrier   points\n");
        long pts = 0;
        for (int t = 0; t < T; ++t) {
            const auto& st = r.stats[t];
            std::fprintf(stderr, "#   %3d %10.6f %10.6f %10.6f %8ld\n", t, st.busy, st.loop - st.busy,
                         r.t_phase1 - st.loop, st.points);
            pts += st.points;
        }
        std::fprintf(stderr, "#   phase1=%.6f  max_busy=%.6f  mean_busy=%.6f  lambda=%.4f  "
                             "overhead/phase1=%.2f%%  points_ok=%s\n",
                     r.t_phase1, max_busy, sum_busy / T, lambda,
                     r.t_phase1 > 0 ? 100.0 * (sum_overhead / T) / r.t_phase1 : 0.0,
                     pts == n ? "yes" : "NO");
    }
    long mismatch = -1;
    if (verify) {
        auto ref = run_sequential(*filter, *tree, n);
        mismatch = 0;
        for (int i = 0; i < n; ++i) mismatch += (ref[i] != r.label[i]);
    }
    if (!out.empty()) {
        std::ofstream f(out, std::ios::binary);
        f.write(reinterpret_cast<const char*>(r.label.data()), n);
    }
    long kept = 0; for (auto v : r.label) kept += v;
    if (header)
        std::printf("filter,config,threads,n,regions,t_build,t_plan,t_phase1,t_phase2,lambda,sched_overhead,kept,mismatch\n");
    std::printf("%s,%s,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.4f,%.6f,%ld,%ld\n",
                filter->name().c_str(), config.c_str(), threads, n, (int)plan.chunks.size(),
                t_build, t_plan, r.t_phase1, r.t_phase2, lambda, sum_overhead / T, kept, mismatch);
    return mismatch > 0 ? 2 : 0;
}
