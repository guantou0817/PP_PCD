
#pragma once

#include <algorithm>
#include <functional>
#include <queue>
#include <random>
#include <vector>
#include <chrono>
#include <iostream>
#include <omp.h>

#include "kdtree.hpp"

// Partition the KD-tree into regions.
// The number of regions is approximately regions_per_thread * threads,
// rounded up to the nearest power of two, subject to max_depth.
inline std::vector<Region> partition_regions(
    const KDTree& tree,
    int threads,
    int regions_per_thread = 16
) {
    int d = 0;
    while ((1 << d) < regions_per_thread * threads) ++d;

    d = std::min(d, tree.max_depth());
    return tree.subtree_ranges(d);
}

// Cache sampled kNN distances for P5.
struct SampleCache {
    int k = 0;
    std::vector<int> slot;
    std::vector<double> dist;

    const double* get(int i) const {
        return slot[i] < 0
            ? nullptr
            : &dist[static_cast<size_t>(slot[i]) * k];
    }
};

enum class CostModel {
    Count,
    NodeVisit
};

inline std::vector<double> estimate_workload(
    const KDTree& tree,
    const std::vector<Region>& regions,
    CostModel model,
    int k,
    double sample_ratio,
    SampleCache* cache,
    unsigned seed = 1,
    int threads = 0
) {
    std::vector<double> W(regions.size());

    if (model == CostModel::Count) {
        for (size_t j = 0; j < regions.size(); ++j) {
            W[j] = regions[j].end - regions[j].begin;
        }
        return W;
    }

    if (threads <= 0) {
        threads = omp_get_max_threads();
    }

    const auto& perm = tree.perm();

    // Step 1: Randomly sample points from each region.
    std::mt19937 rng(seed);
    std::vector<std::vector<int>> samples(regions.size());

    size_t total_samples = 0;

    for (size_t j = 0; j < regions.size(); ++j) {
        const int Nj = regions[j].end - regions[j].begin;

        if (Nj == 0) {
            W[j] = 0;
            continue;
        }

        const int s = std::min(
            Nj,
            std::max(32, static_cast<int>(Nj * sample_ratio))
        );

        std::vector<int> pick(
            perm.begin() + regions[j].begin,
            perm.begin() + regions[j].end
        );

        std::shuffle(pick.begin(), pick.end(), rng);
        pick.resize(s);

        samples[j] = std::move(pick);
        total_samples += s;
    }

    // Step 2: Allocate cache storage when enabled.
    if (cache) {
        cache->k = k;
        cache->slot.assign(perm.size(), -1);
        cache->dist.resize(total_samples * k);

        size_t slot = 0;

        for (const auto& region_samples : samples) {
            for (int i : region_samples) {
                cache->slot[i] = static_cast<int>(slot++);
            }
        }
    }

    // Step 3: Estimate node visits in parallel.
    #pragma omp parallel num_threads(threads)
    {
        std::vector<int> idx(k);
        std::vector<double> dist(k);

        #pragma omp for schedule(dynamic, 1)
        for (int j = 0; j < static_cast<int>(regions.size()); ++j) {
            const int Nj = regions[j].end - regions[j].begin;

            if (Nj == 0) {
                continue;
            }

            long total = 0;

            for (int i : samples[j]) {
                int visits = 0;

                tree.knn_count<true>(
                    i, k, idx.data(), dist.data(), visits
                );

                total += visits;

                // Store sampled distances in cache.
                if (cache) {
                    const size_t offset =
                        static_cast<size_t>(cache->slot[i]) * k;

                    std::copy(
                        dist.begin(),
                        dist.end(),
                        cache->dist.begin() + offset
                    );
                }
            }

            const double V_hat =
                static_cast<double>(total) / samples[j].size();

            W[j] = Nj * (V_hat > 0 ? V_hat : 1.0);
        }
    }

    return W;
}

// Assign regions to threads using Longest Processing Time (LPT).
inline std::vector<std::vector<int>> assign_regions(
    const std::vector<double>& W,
    int threads
) {
    std::vector<int> order(W.size());

    for (size_t j = 0; j < W.size(); ++j) {
        order[j] = static_cast<int>(j);
    }

    std::stable_sort(
        order.begin(),
        order.end(),
        [&](int a, int b) {
            return W[a] > W[b];
        }
    );

    using Load = std::pair<double, int>;

    std::priority_queue<
        Load,
        std::vector<Load>,
        std::greater<Load>
    > heap;

    for (int t = 0; t < threads; ++t) {
        heap.push({0.0, t});
    }

    std::vector<std::vector<int>> assign(threads);

    for (int j : order) {
        const Load top = heap.top();
        heap.pop();

        assign[top.second].push_back(j);
        heap.push({top.first + W[j], top.second});
    }

    return assign;
}