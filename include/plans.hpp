#pragma once
// ===================== Person 3：由設定名稱組出 ExecutionPlan =====================
#include <stdexcept>
#include <string>
#include "executor.hpp"
#include <chrono>
#include <iostream>

inline ExecutionPlan make_plan(const std::string& config, const KDTree& tree, int n, int threads,
                               const Filter& f, double sample_ratio, SampleCache& cache,
                               int regions_per_thread = 16) {
    ExecutionPlan plan;
    const auto regions = partition_regions(tree, threads, regions_per_thread);       // P2 用它決定 chunk 大小
    const int M = (int)regions.size();
    auto region_chunks = [&] {
        std::vector<Chunk> c; for (auto& r : regions) c.emplace_back(r.begin, r.end); return c;
    };
    if (config == "P1") {
        plan.perm = identity_perm(n);
        plan.chunks = equal_chunks(n, threads);
        plan.schedule = omp_sched_static;
    } else if (config == "P2" || config == "P2g") {
        plan.perm = identity_perm(n);
        plan.chunks = equal_chunks(n, M);                  // 與 P3 相同的 chunk 數與大小
        plan.schedule = config == "P2" ? omp_sched_dynamic : omp_sched_guided;
    } else if (config == "P3") {
        plan.perm = tree.perm();
        plan.chunks = region_chunks();
        plan.schedule = omp_sched_dynamic;
    } else if (config == "P4" || config == "P5") {
        plan.perm = tree.perm();
        plan.chunks = region_chunks();
        const auto model = config == "P4" ? CostModel::Count : CostModel::NodeVisit;

        using Clock = std::chrono::steady_clock;

        auto t0 = Clock::now();

        const auto W = estimate_workload(
            tree, regions, model, f.k(), sample_ratio,
            config == "P5" ? &cache : nullptr,
            1, threads
        );

        auto t1 = Clock::now();

        plan.assignment = assign_regions(W, threads);

        auto t2 = Clock::now();

        if (config == "P5") {
            plan.cache = &cache;

            const double estimate_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();

            const double assign_ms =
                std::chrono::duration<double, std::milli>(t2 - t1).count();

            std::cerr << "[P5 Profiling]"
                      << " estimate_workload = " << estimate_ms << " ms"
                      << ", assign_regions = " << assign_ms << " ms"
                      << ", cached_points = " << cache.dist.size() / cache.k
                      << ", cached_distances = " << cache.dist.size()
                      << '\n';
        }
    } else {
        throw std::runtime_error("unknown config: " + config);
    }
    return plan;
}
