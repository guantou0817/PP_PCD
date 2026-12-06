
#pragma once

// ===================== Person 2：KD-tree =====================
// 對應介面表：build_kdtree()、get_neighbors()
//
// 使用 KD-tree 進行 kNN 搜尋。
// Node 保存建構時的切分資訊，避免遞迴排列 perm_ 後
// 導致搜尋使用錯誤的切分平面。

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "neighbor_search.hpp"

struct Region {
    int begin, end;   // perm 裡的 [begin, end)，一棵子樹 = 一個區域
};

class KDTree : public NeighborSearch {
public:
    // 建構 KD-tree
    // 建構完成後唯讀，所有 thread 可以共用
    KDTree(const PointCloud& pc, int leaf_size = 16)
        : pc_(pc), B_(leaf_size), root_(-1) {

        if (B_ < 1) {
            throw std::invalid_argument("leaf_size must be >= 1");
        }

        perm_.resize(pc.size());
        for (int i = 0; i < pc.size(); ++i) {
            perm_[i] = i;
        }

        if (pc.size() > 0) {
            root_ = build(0, pc.size(), 0);
        }
    }

    // 第 q 點 → 最近 k 個點（含自己）
    // dist 由近到遠，單位為實際距離
    void knn(int q, int k, int* idx, double* dist) const override {
        int visits = 0;
        knn_count<false>(q, k, idx, dist, visits);
    }

    // 計數版本：
    // visits = 這次查詢進入的節點數（internal + leaf）
    template <bool COUNT>
    void knn_count(
        int q,
        int k,
        int* idx,
        double* dist,
        int& visits
    ) const {

        visits = 0;

        const int n = pc_.size();

        if (q < 0 || q >= n) {
            throw std::out_of_range("query point index out of range");
        }

        if (k <= 0 || k > n) {
            throw std::invalid_argument(
                "k must be between 1 and point count"
            );
        }

        // Max-Heap：
        // heap.front() 是目前 k 個候選點中最遠的一個。
        // pair 先比較距離平方，再比較原始 point index。
        std::vector<std::pair<double, int>> best;
        best.reserve(k);

        const double qx = pc_.x[q];
        const double qy = pc_.y[q];
        const double qz = pc_.z[q];

        search<COUNT>(
            root_,
            qx, qy, qz,
            k, best, visits
        );

        // 依距離平方由近到遠排序
        std::sort_heap(best.begin(), best.end());

        for (int i = 0; i < k; ++i) {
            idx[i] = best[i].second;
            dist[i] = std::sqrt(best[i].first);
        }
    }

    // KD-tree 順序：同一棵子樹的點在 perm 裡連續
    const std::vector<int>& perm() const {
        return perm_;
    }

    // 深度 d 的所有子樹區間，供 partition_regions() 使用
    std::vector<Region> subtree_ranges(int depth) const {
        std::vector<Region> out;
        collect(0, (int)perm_.size(), 0, depth, out);
        return out;
    }

    int max_depth() const {
        int n = static_cast<int>(pc_.size());
        int depth = 0;

        // 每次沿著較大的子樹往下計算
        while (n > B_) {
            n = n / 2 + n % 2;  // ceil(n / 2)
            ++depth;
        }

        return depth;
    }

private:
    // ===================== Node =====================

    struct Node {
        int begin;
        int end;

        int axis;
        double split_value;

        int left;
        int right;

        bool is_leaf;
    };

    // ===================== Coordinate =====================

    float coord(int i, int axis) const {
        return axis == 0 ? pc_.x[i]
             : axis == 1 ? pc_.y[i]
                         : pc_.z[i];
    }

    double query_coord(
        double qx,
        double qy,
        double qz,
        int axis
    ) const {
        return axis == 0 ? qx
             : axis == 1 ? qy
                         : qz;
    }

    double distance_squared(
        int i,
        double qx,
        double qy,
        double qz
    ) const {

        const double dx = pc_.x[i] - qx;
        const double dy = pc_.y[i] - qy;
        const double dz = pc_.z[i] - qz;

        return dx * dx + dy * dy + dz * dz;
    }

    // ===================== Build =====================

    // 建構 KD-tree，回傳此節點在 nodes_ 中的 index
    int build(int b, int e, int depth) {

        const int node_id = (int)nodes_.size();

        // 先建立節點，之後再填入左右子節點
        nodes_.push_back({
            b, e,
            -1, 0.0,
            -1, -1,
            true
        });

        // Leaf：不再切分
        if (e - b <= B_) {
            return node_id;
        }

        const int axis = depth % 3;
        const int mid = b + (e - b) / 2;

        // 中位數切分
        std::nth_element(
            perm_.begin() + b,
            perm_.begin() + mid,
            perm_.begin() + e,
            [&](int a, int c) {
                return coord(a, axis) < coord(c, axis);
            }
        );

        // 重要：必須在遞迴建構子樹之前保存切分座標。
        // 右子樹的 nth_element 可能重新排列 perm_[mid]。
        const double split_value = coord(perm_[mid], axis);

        nodes_[node_id].axis = axis;
        nodes_[node_id].split_value = split_value;
        nodes_[node_id].is_leaf = false;

        // 左右子樹的點仍然分別位於 [b, mid) 和 [mid, e)
        const int left_id = build(b, mid, depth + 1);
        const int right_id = build(mid, e, depth + 1);

        nodes_[node_id].left = left_id;
        nodes_[node_id].right = right_id;

        return node_id;
    }

    // ===================== Search =====================

    template <bool COUNT>
    void search(
        int node_id,
        double qx,
        double qy,
        double qz,
        int k,
        std::vector<std::pair<double, int>>& best,
        int& visits
    ) const {

        if (node_id < 0) {
            return;
        }

        const Node& node = nodes_[node_id];

        // 計算進入的節點數
        if constexpr (COUNT) {
            ++visits;
        }

        // Leaf：直接掃描其中所有點
        if (node.is_leaf) {

            for (int i = node.begin; i < node.end; ++i) {
                const int point_id = perm_[i];

                const double d2 = distance_squared(
                    point_id, qx, qy, qz
                );

                const std::pair<double, int> candidate(
                    d2, point_id
                );

                if ((int)best.size() < k) {
                    best.push_back(candidate);
                    std::push_heap(best.begin(), best.end());
                }
                else if (candidate < best.front()) {
                    std::pop_heap(best.begin(), best.end());
                    best.back() = candidate;
                    std::push_heap(best.begin(), best.end());
                }
            }

            return;
        }

        // Internal node：使用建構時保存的切分資訊
        const double q_value = query_coord(
            qx, qy, qz, node.axis
        );

        const double delta = q_value - node.split_value;
        const double delta2 = delta * delta;

        int near_child;
        int far_child;

        if (q_value < node.split_value) {
            near_child = node.left;
            far_child = node.right;
        }
        else {
            near_child = node.right;
            far_child = node.left;
        }

        // 先搜尋 query point 所在的一側
        search<COUNT>(
            near_child,
            qx, qy, qz,
            k, best, visits
        );

        // 回溯剪枝：
        // 如果目前候選點不足 k 個，必須繼續搜尋。
        // 否則，只有切分平面距離不大於目前最遠候選點時，
        // 才需要搜尋另一側。
        //
        // 使用 <= 是為了保留等距點的 index tie-breaking 正確性。
        if ((int)best.size() < k ||
            delta2 <= best.front().first) {

            search<COUNT>(
                far_child,
                qx, qy, qz,
                k, best, visits
            );
        }
    }

    // ===================== Region Collection =====================

    void collect(
        int b,
        int e,
        int depth,
        int target,
        std::vector<Region>& out
    ) const {

        if (b >= e) {
            return;
        }

        if (depth == target || e - b <= B_) {
            out.push_back({b, e});
            return;
        }

        const int mid = b + (e - b) / 2;

        collect(b, mid, depth + 1, target, out);
        collect(mid, e, depth + 1, target, out);
    }

    // ===================== Data =====================

    const PointCloud& pc_;
    int B_;

    std::vector<int> perm_;
    std::vector<Node> nodes_;

    int root_;
};
