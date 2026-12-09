// ===== ??·è??æª?ï¼?ä¸?ç¨®æ¿¾æ³? ?? ä¸?ç¨®è¨­å®? ??? ä¸?è¡? CSVï¼?Person 1 ??? benchmark ??³æ?¬å?¼å?«å??ï¼?=====
// ./denoise --input frame.bin  --filter sor --config P3 --threads 8 [--out x.label] [--verify] [--header]
// ./denoise --synthetic 20000  --filter dsor --config P5 --threads 2 --verify
//   --stats      ï¼???? stderr ??°å?ºæ????? thread ??? busy / ???ç¨??????? / barrier ç­?å¾?ï¼?ä»¥å?? thread ç¶?å®?è¨­å??
//   --repeat R   ï¼?æ¿¾æ³¢???è·? R æ¬¡ï??çµ? perf stat ??¨ï??è®?æ¿¾æ³¢ä¸»å??è¨???¸ï??ï¼?CSV ??±æ??å¾?ä¸?æ¬?
//   --build M    ï¼?å»ºæ¨¹??¹å?? seq | task | parï¼????è¨? parï¼?task + å¤§ç??é»?å¹³è??ä¸­ä????¸é?¸å??ï¼?
#include <omp.h>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include "plans.hpp"

int main(int argc, char** argv) {
    std::string input, filter_name = "sor", config = "P1", out, region_csv;
    int threads = omp_get_max_threads(), synthetic = 0, repeat = 1;
    double sample_ratio = 0.02;
    bool verify = false, header = false, stats = false;
    std::string build_mode = "par";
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
        else if (k == "--region-csv") region_csv = next();
        else if (k == "--verify") verify = true;
        else if (k == "--header") header = true;
        else if (k == "--stats") stats = true;
        else if (k == "--repeat") repeat = std::max(1, std::stoi(next()));
        else if (k == "--build") build_mode = next();
    }
    // ---- Person 1ï¼?è®?è³???? ----
    PointCloud pc = synthetic > 0 ? synthetic_cloud(synthetic) : load_bin(input);
    const int n = pc.size();
    auto filter = make_filter(filter_name, pc);

    // ---- Person 2ï¼?å»ºæ¨¹ï¼?OpenMP task + å¤§ç??é»?å¹³è??ä¸­ä????¸é?¸å??ï¼?è¦? BuildModeï¼?----
    double t = omp_get_wtime();
    const BuildMode bm = build_mode == "seq" ? BuildMode::Sequential
                       : build_mode == "task" ? BuildMode::Task : BuildMode::ParSelect;
    if (build_mode != "seq" && build_mode != "task" && build_mode != "par")
        throw std::runtime_error("unknown --build: " + build_mode);
    KDTree tree(pc, 16, threads, bm);   // leaf size 16
    const double t_build = omp_get_wtime() - t;

    // ---- Person 2 + 3ï¼??????????ä¼°è??????????? ??? ??·è??è¨???? ----
    SampleCache cache;
    t = omp_get_wtime();
    ExecutionPlan plan = make_plan(config, tree, n, threads, *filter, sample_ratio, cache);
    const double t_plan = omp_get_wtime() - t;

    // ---- Person 3ï¼?å¹³è??æ¿¾æ³¢ ----
    RunResult r;
    for (int rep = 0; rep < repeat; ++rep) r = parallel_denoise(*filter, tree, n, plan, threads);

    // ---- ???æ¨? ----
    const int T = r.threads_used > 0 ? r.threads_used : threads;   // ??¨å¯¦??? thread ??¸ç??å¹³å??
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
    if (stats) {
        // phase1 ?????? = busyï¼???????é»?ï¼?+ ???ç¨??????·ï????? runtime ??? chunkï¼?+ barrier ç­?å¾?ï¼????å®?ç­???¥äººï¼?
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
        auto ref = run_sequential(*filter, tree, n);
        mismatch = 0;
        for (int i = 0; i < n; ++i) mismatch += (ref[i] != r.label[i]);
    }
    if (!out.empty()) {
        std::ofstream f(out, std::ios::binary);
        f.write(reinterpret_cast<const char*>(r.label.data()), n);
    }

    if (!region_csv.empty()) {
        std::ofstream csv(region_csv);
        if (!csv) {
            throw std::runtime_error("cannot open region CSV: " + region_csv);
        }

        csv << "filter,config,threads,region_id,region_points,"
            "workload,execution_time_ms,assigned_thread\n";

        for (size_t j = 0; j < plan.chunks.size(); ++j) {
            const int points = plan.chunks[j].second - plan.chunks[j].first;
            const double workload =
                j < plan.workload.size() ? plan.workload[j] : 0.0;

            csv << filter->name() << ','
                << config << ','
                << T << ','
                << j << ','
                << points << ','
                << workload << ','
                << r.chunk_times[j] * 1000.0 << ','
                << r.chunk_threads[j] << '\n';
        }
    }

    long kept = 0; for (auto v : r.label) kept += v;
    if (header)
        std::printf("filter,config,threads,n,regions,t_build,t_plan,t_phase1,t_phase2,lambda,sched_overhead,kept,mismatch\n");
    std::printf("%s,%s,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.4f,%.6f,%ld,%ld\n",
                filter->name().c_str(), config.c_str(), threads, n, (int)plan.chunks.size(),
                t_build, t_plan, r.t_phase1, r.t_phase2, lambda, sum_overhead / T, kept, mismatch);
    return mismatch > 0 ? 2 : 0;
}
