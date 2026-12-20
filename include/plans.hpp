#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

#include "executor.hpp"
#include "regions.hpp"
#include "workload.hpp"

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

    const auto t0 = std::chrono::high_resolution_clock::now();

    // Partition the KD-tree into regions.
    const auto regions = partition_regions(
        tree, threads, regions_per_thread
    );

    const auto t1 = std::chrono::high_resolution_clock::now();

    // Estimate workload for each region.
    const auto model =
        config == "P4" ? CostModel::Count : CostModel::NodeVisit;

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

    const auto t2 = std::chrono::high_resolution_clock::now();

    // Assign regions to threads using LPT scheduling.
    plan.regions = assign_regions(regions, W, threads);

    const auto t3 = std::chrono::high_resolution_clock::now();

    plan.t_estimate =
        std::chrono::duration<double, std::milli>(t2 - t1).count();

    plan.t_assignment =
        std::chrono::duration<double, std::milli>(t3 - t2).count();

    // Store the cache pointer only when caching is enabled.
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

    return plan;
}