#pragma once
// ===================== Person 2：分區、成本估計、LPT =====================
// 對應介面表：partition_regions()、estimate_workload()、assign_regions()
#include <omp.h>
#include <algorithm>
#include <functional>
#include <queue>
#include <random>
#include <vector>
#include "kdtree.hpp"

// partition_regions()：KD-tree → Regions（深度 d 的子樹，共 M = 2^d 個）
inline std::vector<Region> partition_regions(const KDTree& tree, int threads) {
    int d = 0; while ((1 << d) < 8 * threads) ++d;      // d = ceil(log2(8T))
    d = std::min(d, tree.max_depth());                   // 不超過樹深
    return tree.subtree_ranges(d);
}

// 抽樣點的 kNN 結果快取：抽到的點不必在濾波時重查（但仍照常算統計與判斷）
struct SampleCache {
    int k = 0;
    std::vector<int> slot;        // slot[i] = 第 i 點在 dist 裡的位置；-1 表示沒抽到
    std::vector<double> dist;     // 每個抽樣點 k 個距離
    const double* get(int i) const { return slot[i] < 0 ? nullptr : &dist[(size_t)slot[i] * k]; }
};

enum class CostModel { Count, NodeVisit };   // P4：W = N_j；P5：W = N_j · V̂_j

// estimate_workload()：Regions → Workloads（P5 會同時填好 cache）
// 平行版：每個區域各自抽樣、各自查 kNN，區域之間互不相依。
//   - 每個區域用自己的 RNG（seed + j），抽到哪些點與 thread 數、排程無關 → 結果可重現
//   - 先循序算好每個區域在 cache 裡的起點（prefix sum），各 thread 寫自己那段，不需加鎖
inline std::vector<double> estimate_workload(const KDTree& tree, const std::vector<Region>& regions,
                                             CostModel model, int k, double sample_ratio,
                                             SampleCache* cache, unsigned seed = 1, int threads = 0) {
    const int M = (int)regions.size();
    std::vector<double> W(M);
    if (model == CostModel::Count) {
        for (int j = 0; j < M; ++j) W[j] = regions[j].end - regions[j].begin;
        return W;
    }
    const auto& perm = tree.perm();
    // 每個區域抽幾個點、在 cache 裡從第幾格開始
    std::vector<int> S(M);
    std::vector<long> offset(M + 1, 0);
    for (int j = 0; j < M; ++j) {
        const int Nj = regions[j].end - regions[j].begin;
        S[j] = Nj == 0 ? 0 : std::min(Nj, std::max(32, (int)(Nj * sample_ratio)));
        offset[j + 1] = offset[j] + S[j];
    }
    if (cache) {
        cache->k = k;
        cache->slot.assign(perm.size(), -1);
        cache->dist.assign((size_t)offset[M] * k, 0.0);
    }
    if (threads <= 0) threads = omp_get_max_threads();
    #pragma omp parallel num_threads(threads)
    {
        std::vector<int> idx(k), pick;
        #pragma omp for schedule(dynamic, 1)
        for (int j = 0; j < M; ++j) {
            const int Nj = regions[j].end - regions[j].begin;
            if (Nj == 0) { W[j] = 0; continue; }
            // 不重複抽樣：在區域內打亂後取前 S[j] 個
            std::mt19937 rng(seed + (unsigned)j);
            pick.assign(perm.begin() + regions[j].begin, perm.begin() + regions[j].end);
            std::shuffle(pick.begin(), pick.end(), rng);
            long total = 0;
            std::vector<double> local(k);
            for (int t = 0; t < S[j]; ++t) {
                const int i = pick[t];
                int visits = 0;
                double* d = cache ? &cache->dist[(size_t)(offset[j] + t) * k] : local.data();
                tree.knn_count<true>(i, k, idx.data(), d, visits);
                total += visits;
                if (cache) cache->slot[i] = (int)(offset[j] + t);   // 每點只屬於一個區域，不會衝突
            }
            const double V_hat = (double)total / S[j];
            W[j] = Nj * (V_hat > 0 ? V_hat : 1.0);   // 替身 knn 不計數時 V̂=0，先退回點數
        }
    }
    return W;
}

// assign_regions()：Workloads + Threads → Assignment（LPT：大的先排，給目前最輕的 thread）
inline std::vector<std::vector<int>> assign_regions(const std::vector<double>& W, int threads) {
    std::vector<int> order(W.size());
    for (size_t j = 0; j < W.size(); ++j) order[j] = (int)j;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return W[a] > W[b]; });
    using Load = std::pair<double, int>;                       // (累積工作量, thread)
    std::priority_queue<Load, std::vector<Load>, std::greater<Load>> heap;
    for (int t = 0; t < threads; ++t) heap.push({0.0, t});
    std::vector<std::vector<int>> assign(threads);
    for (int j : order) {
        const Load top = heap.top(); heap.pop();   // 不用 structured binding，舊版 GCC 也能編
        assign[top.second].push_back(j);
        heap.push({top.first + W[j], top.second});
    }
    return assign;
}
