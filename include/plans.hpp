#pragma once
// ===================== Person 3：由設定名稱組出 ExecutionPlan =====================
#include <stdexcept>
#include <string>
#include "executor.hpp"

inline ExecutionPlan make_plan(const std::string& config, const KDTree& tree, int n, int threads,
                               const Filter& f, double sample_ratio, SampleCache& cache) {
    ExecutionPlan plan;
    const auto regions = partition_regions(tree, threads);       // P2 用它決定 chunk 大小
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
        const auto W = estimate_workload(tree, regions, model, f.k(), sample_ratio,
                                         config == "P5" ? &cache : nullptr, 1, threads);
        plan.assignment = assign_regions(W, threads);
        if (config == "P5") plan.cache = &cache;
    } else {
        throw std::runtime_error("unknown config: " + config);
    }
    return plan;
}
