#pragma once
// ===================== Person 2：KD-tree =====================
// 對應介面表：build_kdtree()、get_neighbors()
// 目前是「可編譯的替身」：perm/子樹用遞迴中位數切分（正確），
// knn 暫時呼叫暴力法。Person 2 把 knn 換成真正的樹搜尋即可，介面不變。
#include <algorithm>
#include <vector>
#include "neighbor_search.hpp"

struct Region { int begin, end; };   // perm 裡的 [begin, end)，一棵子樹 = 一個區域

class KDTree : public NeighborSearch {
public:
    // build_kdtree()：Point Cloud → KD-tree（建一次，之後唯讀，所有 thread 共用）
    KDTree(const PointCloud& pc, int leaf_size = 16) : pc_(pc), B_(leaf_size), brute_(pc) {
        perm_.resize(pc.size());
        for (int i = 0; i < pc.size(); ++i) perm_[i] = i;
        build(0, pc.size(), 0);
    }

    // get_neighbors()：第 q 點 → 最近 k 點（含自己），dist 由近到遠
    void knn(int q, int k, int* idx, double* dist) const override {
        int unused; knn_count<false>(q, k, idx, dist, unused);
    }
    // 計數版本：visits = 這次查詢進入的節點數（內部 + leaf），給 estimate_workload() 用
    template <bool COUNT>
    void knn_count(int q, int k, int* idx, double* dist, int& visits) const {
        visits = 0;
        brute_.knn(q, k, idx, dist);   // TODO(Person 2)：換成樹搜尋，COUNT 時累加 visits
    }

    // KD-tree 順序：同一棵子樹的點在 perm 裡是連續一段（P3–P5 使用）
    const std::vector<int>& perm() const { return perm_; }
    // 深度 d 的所有子樹（共 2^d 個），供 partition_regions() 使用
    std::vector<Region> subtree_ranges(int depth) const {
        std::vector<Region> out;
        collect(0, (int)perm_.size(), 0, depth, out);
        return out;
    }
    int max_depth() const {               // ⌊log2(N/B)⌋：d 的上限
        int d = 0; while (((long)pc_.size() >> (d + 1)) >= B_) ++d; return d;
    }

private:
    float coord(int i, int axis) const { return axis == 0 ? pc_.x[i] : axis == 1 ? pc_.y[i] : pc_.z[i]; }
    // 中位數切分 index 陣列，切分軸 x→y→z 輪替
    void build(int b, int e, int depth) {
        if (e - b <= B_) return;
        const int axis = depth % 3, mid = b + (e - b) / 2;
        std::nth_element(perm_.begin() + b, perm_.begin() + mid, perm_.begin() + e,
                         [&](int a, int c) { return coord(a, axis) < coord(c, axis); });
        build(b, mid, depth + 1); build(mid, e, depth + 1);
    }
    void collect(int b, int e, int depth, int target, std::vector<Region>& out) const {
        if (depth == target || e - b <= B_) { out.push_back({b, e}); return; }
        const int mid = b + (e - b) / 2;
        collect(b, mid, depth + 1, target, out); collect(mid, e, depth + 1, target, out);
    }
    const PointCloud& pc_;
    int B_;
    std::vector<int> perm_;
    BruteForceKNN brute_;
};
