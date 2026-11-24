// ===== 執行檔：一種濾波 × 一種設定 → 一行 CSV（Person 1 的 benchmark 腳本呼叫它）=====
// ./denoise --input frame.bin  --filter sor --config P3 --threads 8 [--out x.label] [--verify] [--header]
// ./denoise --synthetic 20000  --filter dsor --config P5 --threads 2 --verify
#include <omp.h>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include "plans.hpp"

int main(int argc, char** argv) {
    std::string input, filter_name = "sor", config = "P1", out;
    int threads = omp_get_max_threads(), synthetic = 0;
    double sample_ratio = 0.02;
    bool verify = false, header = false;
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
    }
    // ---- Person 1：讀資料 ----
    PointCloud pc = synthetic > 0 ? synthetic_cloud(synthetic) : load_bin(input);
    const int n = pc.size();
    auto filter = make_filter(filter_name, pc);

    // ---- Person 2：建樹（循序，Amdahl 瓶頸）----
    double t = omp_get_wtime();
    KDTree tree(pc, 16);
    const double t_build = omp_get_wtime() - t;

    // ---- Person 2 + 3：分區、估計、分配 → 執行計畫 ----
    SampleCache cache;
    t = omp_get_wtime();
    ExecutionPlan plan = make_plan(config, tree, n, threads, *filter, sample_ratio, cache);
    const double t_plan = omp_get_wtime() - t;

    // ---- Person 3：平行濾波 ----
    RunResult r = parallel_denoise(*filter, tree, n, plan, threads);

    // ---- 指標 ----
    double max_busy = 0, sum_busy = 0, sum_overhead = 0;
    for (const auto& st : r.stats) {
        max_busy = std::max(max_busy, st.busy);
        sum_busy += st.busy;
        sum_overhead += st.loop - st.busy;
    }
    const double lambda = sum_busy > 0 ? max_busy / (sum_busy / threads) : 1.0;
    long mismatch = -1;
    if (verify) {
        auto ref = run_sequential(*filter, tree, n);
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
    std::printf("%s,%s,%d,%d,%zu,%.6f,%.6f,%.6f,%.6f,%.4f,%.6f,%ld,%ld\n",
                filter->name().c_str(), config.c_str(), threads, n, plan.chunks.size(),
                t_build, t_plan, r.t_phase1, r.t_phase2, lambda, sum_overhead / threads, kept, mismatch);
    return mismatch > 0 ? 2 : 0;
}
