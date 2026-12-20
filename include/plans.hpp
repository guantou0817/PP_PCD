#pragma once

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "executor.hpp"

// Build an execution plan for P1-P5.
inline ExecutionPlan make_plan(
    const std::string& config,
    const KDTree& tree,
    int n,
    int threads,
    const Filter& f,
    double sample_ratio,
    SampleCache& cache,
    int regions_per_thread = 16,
    bool enable_cache = true
) {
    ExecutionPlan plan;

    using Clock = std::chrono::steady_clock;

    // Partition the KD-tree into regions.
    const auto t0 = Clock::now();

    const auto regions = partition_regions(
        tree, threads, regions_per_thread
    );

    const auto t1 = Clock::now();

    plan.t_partition =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    const int M = static_cast<int>(regions.size());

    // Convert region ranges into chunks.
    auto region_chunks = [&]() {
        std::vector<Chunk> chunks;
        chunks.reserve(regions.size());

        for (const auto& r : regions) {
            chunks.emplace_back(r.begin, r.end);
        }

        return chunks;
    };

    // P1: Original point order + static scheduling.
    if (config == "P1") {
        const auto tc0 = Clock::now();

        plan.perm = identity_perm(n);
        plan.chunks = equal_chunks(n, threads);
        plan.schedule = omp_sched_static;

        const auto tc1 = Clock::now();

        plan.t_chunks =
            std::chrono::duration<double, std::milli>(tc1 - tc0).count();
    }

    // P2/P2g: Original point order + dynamic/guided scheduling.
    else if (config == "P2" || config == "P2g") {
        const auto tc0 = Clock::now();

        plan.perm = identity_perm(n);
        plan.chunks = equal_chunks(n, M);
        plan.schedule =
            (config == "P2")
                ? omp_sched_dynamic
                : omp_sched_guided;

        const auto tc1 = Clock::now();

        plan.t_chunks =
            std::chrono::duration<double, std::milli>(tc1 - tc0).count();
    }

    // P3: KD-tree order + dynamic scheduling.
    else if (config == "P3") {
        const auto tc0 = Clock::now();

        plan.perm = tree.perm();
        plan.chunks = region_chunks();
        plan.schedule = omp_sched_dynamic;

        const auto tc1 = Clock::now();

        plan.t_permutation =
            std::chrono::duration<double, std::milli>(tc1 - tc0).count();
    }

    // P4/P5: KD-tree order + workload-aware LPT assignment.
    else if (config == "P4" || config == "P5") {
        const auto tc0 = Clock::now();

        plan.perm = tree.perm();
        plan.chunks = region_chunks();

        const auto tc1 = Clock::now();

        plan.t_permutation =
            std::chrono::duration<double, std::milli>(tc1 - tc0).count();

        // P4 estimates workload by point count.
        // P5 estimates workload by KD-tree node visits.
        const auto model =
            (config == "P4")
                ? CostModel::Count
                : CostModel::NodeVisit;

        const auto te0 = Clock::now();

        const auto W = estimate_workload(
            tree,
            regions,
            model,
            f.k(),
            sample_ratio,
            (config == "P5" && enable_cache) ? &cache : nullptr,
            1,
            threads
        );

        const auto te1 = Clock::now();

        plan.t_estimate =
            std::chrono::duration<double, std::milli>(te1 - te0).count();

        plan.workload = W;

        // Assign regions to threads using LPT scheduling.
        const auto ta0 = Clock::now();

        plan.assignment = assign_regions(W, threads);

        const auto ta1 = Clock::now();

        plan.t_assignment =
            std::chrono::duration<double, std::milli>(ta1 - ta0).count();

        // P5 optionally reuses sampled kNN distances.
        if (config == "P5") {
            plan.cache = enable_cache ? &cache : nullptr;

            const size_t cached_points =
                (enable_cache && cache.k > 0)
                    ? cache.dist.size() / cache.k
                    : 0;

            const size_t cached_distances =
                enable_cache ? cache.dist.size() : 0;

            std::cerr << "[P5 Profiling]"
                      << " estimate_workload = " << plan.t_estimate << " ms"
                      << ", assign_regions = " << plan.t_assignment << " ms"
                      << ", cached_points = " << cached_points
                      << ", cached_distances = " << cached_distances
                      << '\n';
        }
    }

    else {
        throw std::runtime_error("unknown config: " + config);
    }

    return plan;
}