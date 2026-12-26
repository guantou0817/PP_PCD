
#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "plans.hpp"

// Usage:
// ./denoise --input frame.bin --filter sor --config P3 --threads 8
// ./denoise --synthetic 20000 --filter dsor --config P5 --threads 2 --verify
//
// Options:
//   --distribution default|clustered
//   --regions-per-thread R
//   --sample r
//   --disable-cache
//   --no-deduplicate
//   --region-csv FILE
//   --stats
//   --profile   逐點量 kNN / compute 時間（knn_thread_ms_*、compute_thread_ms_* 欄位；預設關閉，開啟會讓 t_phase1 慢約 5%）
//   --repeat R
//   --build seq|task|par
//   --config seq: sequential baseline

int main(int argc, char** argv) {
    std::string input, filter_name = "sor", config = "P1", out, region_csv;
    std::string distribution = "default";

    int threads = omp_get_max_threads(), synthetic = 0, repeat = 1;
    int regions_per_thread = 16;

    double sample_ratio = 0.02;

    bool verify = false, header = false, stats = false, profile = false;
    bool deduplicate = true;
    bool disable_cache = false;

    std::string build_mode = "par";

    // Parse command-line arguments.
    for (int a = 1; a < argc; ++a) {
        std::string k = argv[a];
        auto next = [&]() { return std::string(argv[++a]); };

        if (k == "--input") input = next();
        else if (k == "--synthetic") synthetic = std::stoi(next());
        else if (k == "--distribution") distribution = next();
        else if (k == "--filter") filter_name = next();
        else if (k == "--config") config = next();
        else if (k == "--threads") threads = std::stoi(next());
        else if (k == "--sample") sample_ratio = std::stod(next());
        else if (k == "--regions-per-thread")
            regions_per_thread = std::max(1, std::stoi(next()));
        else if (k == "--disable-cache") disable_cache = true;
        else if (k == "--out") out = next();
        else if (k == "--region-csv") region_csv = next();
        else if (k == "--verify") verify = true;
        else if (k == "--header") header = true;
        else if (k == "--stats") stats = true;
        else if (k == "--profile") profile = true;
        else if (k == "--repeat") repeat = std::max(1, std::stoi(next()));
        else if (k == "--build") build_mode = next();
        else if (k == "--no-deduplicate") deduplicate = false;
    }

    // Sequential baseline uses one thread and sequential KD-tree construction.
    const bool seq = config == "seq";

    if (seq) {
        threads = 1;
        build_mode = "seq";
    }

    // Load input point cloud or generate synthetic data.
    PointCloud pc;

    if (synthetic > 0) {
        if (distribution == "default") {
            pc = synthetic_cloud(synthetic);
        } else if (distribution == "clustered") {
            pc = clustered_cloud(synthetic);
        } else {
            throw std::runtime_error("unknown distribution: " + distribution);
        }
    } else {
        pc = load_bin(input, deduplicate);
    }

    const int n = pc.size();
    auto filter = make_filter(filter_name, pc);

    // Build KD-tree.
    double t = omp_get_wtime();

    const BuildMode bm =
        build_mode == "seq" ? BuildMode::Sequential :
        build_mode == "task" ? BuildMode::Task :
        BuildMode::ParSelect;

    if (build_mode != "seq" && build_mode != "task" && build_mode != "par") {
        throw std::runtime_error("unknown --build: " + build_mode);
    }

    KDTree tree(pc, 16, threads, bm);
    const double t_build = omp_get_wtime() - t;

    // Create execution plan.
    // The sequential baseline does not require a parallel execution plan.
    SampleCache cache;
    ExecutionPlan plan;
    double t_plan = 0;

    if (!seq) {
        t = omp_get_wtime();

        plan = make_plan(
            config,
            tree,
            n,
            threads,
            *filter,
            sample_ratio,
            cache,
            regions_per_thread,
            !disable_cache
        );

        t_plan = omp_get_wtime() - t;
        plan.profile = profile;

        if (stats && config == "P5") {
            const size_t cached_points = cache.k > 0 ? cache.dist.size() / cache.k : 0;
            std::cerr << "[P5 Profiling]"
                      << " estimate_workload = " << plan.t_estimate << " ms"
                      << ", assign_regions = " << plan.t_assignment << " ms"
                      << ", cached_points = " << cached_points
                      << ", cached_distances = " << cache.dist.size()
                      << '\n';
        }
    }

    // Execute filtering.
    RunResult r;

    for (int rep = 0; rep < repeat; ++rep) {
        if (seq) {
            r = RunResult{};

            const double t0 = omp_get_wtime();
            r.label = run_sequential(*filter, tree, n);
            r.t_phase1 = omp_get_wtime() - t0;

            r.threads_used = 1;
            r.stats.resize(1);
            r.stats[0].busy = r.stats[0].loop = r.t_phase1;
            r.stats[0].points = n;
        } else {
            r = parallel_denoise(*filter, tree, n, plan, threads);
        }
    }

    // Collect execution statistics.
    const int T = r.threads_used > 0 ? r.threads_used : threads;

    double max_busy = 0, sum_busy = 0, sum_overhead = 0;
    double sum_knn = 0, max_knn = 0;
    double sum_compute = 0, max_compute = 0;

    for (int tid = 0; tid < T; ++tid) {
        const auto& st = r.stats[tid];

        max_busy = std::max(max_busy, st.busy);
        sum_busy += st.busy;
        sum_overhead += st.loop - st.busy;

        sum_knn += st.knn_time;
        max_knn = std::max(max_knn, st.knn_time);

        sum_compute += st.compute_time;
        max_compute = std::max(max_compute, st.compute_time);
    }

    const double lambda =
        sum_busy > 0 ? max_busy / (sum_busy / T) : 1.0;

    if (r.threads_used != threads) {
        std::fprintf(
            stderr,
            "WARNING: requested %d threads, runtime gave %d\n",
            threads,
            r.threads_used
        );
    }

    // Print per-thread statistics.
    if (stats) {
        static const char* bind_name[] = {
            "false", "true", "master", "close", "spread"
        };

        const int b = (int)omp_get_proc_bind();

        std::fprintf(
            stderr,
            "# %s %s T=%d n=%d proc_bind=%s places=%d\n",
            filter->name().c_str(),
            config.c_str(),
            T,
            n,
            (b >= 0 && b <= 4) ? bind_name[b] : "?",
            omp_get_num_places()
        );

        std::fprintf(
            stderr,
            "#   tid       busy   overhead    barrier   points\n"
        );

        long pts = 0;

        for (int tid = 0; tid < T; ++tid) {
            const auto& st = r.stats[tid];

            std::fprintf(
                stderr,
                "#   %3d %10.6f %10.6f %10.6f %8ld\n",
                tid,
                st.busy,
                st.loop - st.busy,
                r.t_phase1 - st.loop,
                st.points
            );

            pts += st.points;
        }

        std::fprintf(
            stderr,
            "#   phase1=%.6f max_busy=%.6f mean_busy=%.6f "
            "lambda=%.4f overhead/phase1=%.2f%% points_ok=%s\n",
            r.t_phase1,
            max_busy,
            sum_busy / T,
            lambda,
            r.t_phase1 > 0
                ? 100.0 * (sum_overhead / T) / r.t_phase1
                : 0.0,
            pts == n ? "yes" : "NO"
        );
    }

    // Verify against sequential reference implementation.
    long mismatch = -1;

    if (verify) {
        auto ref = run_sequential(*filter, tree, n);
        mismatch = 0;

        for (int i = 0; i < n; ++i) {
            mismatch += (ref[i] != r.label[i]);
        }
    }

    // Write output labels.
    if (!out.empty()) {
        std::ofstream f(out, std::ios::binary);
        f.write(reinterpret_cast<const char*>(r.label.data()), n);
    }

    // Export region-level profiling data.
    if (!region_csv.empty()) {
        std::ofstream csv(region_csv);

        if (!csv) {
            throw std::runtime_error(
                "cannot open region CSV: " + region_csv
            );
        }

        csv << "filter,config,threads,region_id,region_points,"
            << "workload,execution_time_ms,assigned_thread\n";

        for (size_t j = 0; j < plan.chunks.size(); ++j) {
            const int points =
                plan.chunks[j].second - plan.chunks[j].first;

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

    // Count retained points.
    long kept = 0;

    for (auto v : r.label) {
        kept += v;
    }

    // Print CSV header.
    if (header) {
        std::printf(
            "filter,config,threads,n,regions,"
            "t_build,t_plan,t_phase1,t_global_stats_ms,t_phase2,"
            "lambda,sched_overhead,kept,mismatch,"
            "knn_thread_ms_sum,knn_thread_ms_max,"
            "compute_thread_ms_sum,compute_thread_ms_max,"
            "t_partition_ms,t_permutation_ms,t_chunks_ms,"
            "t_estimate_ms,t_assignment_ms\n"
        );
    }

    // Print CSV result.
    std::printf(
        "%s,%s,%d,%d,%d,"
        "%.6f,%.6f,%.6f,%.6f,%.6f,"
        "%.4f,%.6f,%ld,%ld,"
        "%.6f,%.6f,%.6f,%.6f,"
        "%.6f,%.6f,%.6f,%.6f,%.6f\n",

        filter->name().c_str(),
        config.c_str(),
        threads,
        n,
        (int)plan.chunks.size(),

        t_build,
        t_plan,
        r.t_phase1,
        r.t_global_stats * 1000.0,
        r.t_phase2,

        lambda,
        sum_overhead / T,
        kept,
        mismatch,

        sum_knn * 1000.0,
        max_knn * 1000.0,
        sum_compute * 1000.0,
        max_compute * 1000.0,

        plan.t_partition,
        plan.t_permutation,
        plan.t_chunks,
        plan.t_estimate,
        plan.t_assignment
    );

    return mismatch > 0 ? 2 : 0;
}
