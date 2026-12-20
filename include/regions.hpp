#pragma once
// ===================== Person 2ï¼???????????????¬ä¼°è¨????LPT =====================
// å°????ä»???¢è¡¨ï¼?partition_regions()???estimate_workload()???assign_regions()
#include <algorithm>
#include <functional>
#include <queue>
#include <random>
#include <vector>
#include "kdtree.hpp"
#include <chrono>
#include <iostream>
#include <omp.h>

// partition_regions()ï¼?KD-tree ??? Regionsï¼?æ·±åº¦ d ???å­?æ¨¹ï????? M = 2^d ???ï¼?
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

// ??½æ¨£é»???? kNN çµ????å¿«å??ï¼???½å?°ç??é»?ä¸?å¿???¨æ¿¾æ³¢æ???????¥ï??ä½?ä»???§å¸¸ç®?çµ±è???????¤æ?·ï??
struct SampleCache {
    int k = 0;
    std::vector<int> slot;        // slot[i] = ç¬? i é»???? dist è£¡ç??ä½?ç½®ï??-1 è¡¨ç¤ºæ²???½å??
    std::vector<double> dist;     // æ¯??????½æ¨£é»? k ???è·????
    const double* get(int i) const { return slot[i] < 0 ? nullptr : &dist[(size_t)slot[i] * k]; }
};

enum class CostModel { Count, NodeVisit };   // P4ï¼?W = N_jï¼?P5ï¼?W = N_j Â· V??_j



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

    // Step 1: ???å®?????????? regions ?????½æ¨£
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
            Nj, std::max(32, (int)(Nj * sample_ratio))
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

    // Step 2: ?????????ç½? Cacheï¼???¿å??å¹³è??å¯«å?? vector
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

    // Step 3: å¹³è????·è????? region ??? kNN estimation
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

                // æ¯??????½æ¨£é»??????¨ç????? Cache å¯«å?¥ä??ç½?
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



// assign_regions()ï¼?Workloads + Threads ??? Assignmentï¼?LPTï¼?å¤§ç????????ï¼?çµ¦ç?®å?????è¼???? threadï¼?
inline std::vector<std::vector<int>> assign_regions(const std::vector<double>& W, int threads) {
    std::vector<int> order(W.size());
    for (size_t j = 0; j < W.size(); ++j) order[j] = (int)j;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return W[a] > W[b]; });
    using Load = std::pair<double, int>;                       // (ç´¯ç??å·¥ä?????, thread)
    std::priority_queue<Load, std::vector<Load>, std::greater<Load>> heap;
    for (int t = 0; t < threads; ++t) heap.push({0.0, t});
    std::vector<std::vector<int>> assign(threads);
    for (int j : order) {
        const Load top = heap.top(); heap.pop();   // ä¸???? structured bindingï¼??????? GCC ä¹???½ç·¨
        assign[top.second].push_back(j);
        heap.push({top.first + W[j], top.second});
    }
    return assign;
}
