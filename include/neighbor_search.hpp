#pragma once
// ===== 找鄰居的介面（Person 2 的 KD-tree 之後實作同一個介面）=====
#include <algorithm>
#include <cmath>
#include <vector>
#include "point_cloud.hpp"

class NeighborSearch {
public:
    virtual ~NeighborSearch() = default;
    // 找第 q 點最近的 k 個點（包含自己），dist 由近到遠，單位為距離（不是平方）
    virtual void knn(int q, int k, int* idx, double* dist) const = 0;
};

// 暫時替身：暴力法。每次查詢看全部的點，很慢但一定正確。
// 只能用小資料（約 2 萬點以內）測試排程邏輯，不能拿來量效能。
class BruteForceKNN : public NeighborSearch {
public:
    explicit BruteForceKNN(const PointCloud& pc) : pc_(pc) {}
    void knn(int q, int k, int* idx, double* dist) const override {
        const double qx = pc_.x[q], qy = pc_.y[q], qz = pc_.z[q];
        // 維護目前最近的 k 個（以距離平方比較，double 精度）
        std::vector<std::pair<double, int>> best;
        best.reserve(k + 1);
        for (int j = 0; j < pc_.size(); ++j) {
            double dx = pc_.x[j] - qx, dy = pc_.y[j] - qy, dz = pc_.z[j] - qz;
            double d2 = dx * dx + dy * dy + dz * dz;
            if ((int)best.size() < k) {
                best.emplace_back(d2, j);
                std::push_heap(best.begin(), best.end());
            } else if (d2 < best.front().first) {
                std::pop_heap(best.begin(), best.end());
                best.back() = {d2, j};
                std::push_heap(best.begin(), best.end());
            }
        }
        std::sort_heap(best.begin(), best.end());   // 由近到遠
        for (int t = 0; t < k; ++t) { idx[t] = best[t].second; dist[t] = std::sqrt(best[t].first); }
    }
private:
    const PointCloud& pc_;
};
