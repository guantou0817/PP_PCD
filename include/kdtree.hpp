
#pragma once

// ===================== Person 2：KD-tree =====================
// 對應介面表：build_kdtree()、get_neighbors()
//
// 使用 KD-tree 進行 kNN 搜尋。
// Node 保存建構時的切分資訊，避免遞迴排列 perm_ 後
// 導致搜尋使用錯誤的切分平面。

#include <omp.h>
#include <algorithm>
#include <random>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "neighbor_search.hpp"

struct Region {
    int begin, end;   // perm 裡的 [begin, end)，一棵子樹 = 一個區域
};

// 建樹方式
//   Sequential ：循序遞迴 + std::nth_element（原始版本）
//   Task       ：左右子樹各一個 OpenMP task；每個節點的 nth_element 仍是循序
//   ParSelect  ：Task + 大節點（>= PAR_SELECT_MIN 點）的中位數選取也平行（取樣雙 pivot + 平行三向切分）
// Sequential 與 Task 建出的樹完全相同；ParSelect 的 perm 內部順序不同（仍是合法的中位數切分），
// 但同一種方式下，任何 thread 數建出的樹都相同。kNN 結果（距離、編號）三者都相同。
enum class BuildMode { Sequential, Task, ParSelect };

class KDTree : public NeighborSearch {
public:
    // 建構 KD-tree
    // 建構完成後唯讀，所有 thread 可以共用
    // build_threads：建樹用的 thread 數；0 = omp_get_max_threads()
    // mode：建樹方式（見 BuildMode）
    KDTree(const PointCloud& pc, int leaf_size = 16, int build_threads = 0,
           BuildMode mode = BuildMode::ParSelect)
        : pc_(pc), B_(leaf_size), root_(-1), mode_(mode) {

        if (B_ < 1) {
            throw std::invalid_argument("leaf_size must be >= 1");
        }

        perm_.resize(pc.size());
        for (int i = 0; i < pc.size(); ++i) {
            perm_[i] = i;
        }

        if (pc.size() > 0) {
            // 節點編號 = 前序順序（與循序 push_back 版本相同），先配置好整個陣列，
            // 每個 task 只寫自己子樹那段，不需要加鎖
            nodes_.resize(count_nodes(pc.size()));
            if (build_threads <= 0) build_threads = omp_get_max_threads();
            if (mode_ == BuildMode::ParSelect && pc.size() >= PAR_SELECT_MIN) scratch_.resize(pc.size());
            if (mode_ == BuildMode::Sequential) {
                build(0, pc.size(), 0, 0);
            } else {
                // build_threads == 1 也走同一條路（只是 team 只有 1 個 thread），
                // 確保同一種 mode 在任何 thread 數下建出相同的樹
                #pragma omp parallel num_threads(build_threads)
                #pragma omp single nowait
                build(0, pc.size(), 0, 0);
            }
            root_ = 0;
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

    // 子樹 [b, e) 的節點數：只由點數決定（中位數切分 mid = b + n/2）
    int count_nodes(int n) const {
        if (n <= B_) return 1;
        const int half = n / 2;
        // 左右大小相同時只算一次
        const int left = count_nodes(half);
        return 1 + left + (n - half == half ? left : count_nodes(n - half));
    }

    // 子樹點數少於這個值就不再開 task（工作量太小，開 task 的開銷不划算）
    static constexpr int TASK_MIN_POINTS = 1 << 14;
    // 子樹點數 >= 這個值才用平行中位數選取（ParSelect）
    static constexpr int PAR_SELECT_MIN = 1 << 16;

    // 建構 KD-tree：節點 node_id 已預先配置；左子樹 = node_id + 1，右子樹 = 左子樹之後
    void build(int b, int e, int depth, int node_id) {

        Node& node = nodes_[node_id];
        node = {b, e, -1, 0.0, -1, -1, true};

        // Leaf：不再切分
        if (e - b <= B_) {
            return;
        }

        const int axis = depth % 3;
        const int mid = b + (e - b) / 2;

        // 中位數切分
        if (mode_ == BuildMode::ParSelect && e - b >= PAR_SELECT_MIN) {
            par_nth_element(b, e, mid, axis);
        } else {
            std::nth_element(
                perm_.begin() + b,
                perm_.begin() + mid,
                perm_.begin() + e,
                [&](int a, int c) {
                    return coord(a, axis) < coord(c, axis);
                }
            );
        }

        // 重要：必須在遞迴建構子樹之前保存切分座標。
        // 右子樹的 nth_element 可能重新排列 perm_[mid]。
        node.axis = axis;
        node.split_value = coord(perm_[mid], axis);
        node.is_leaf = false;

        const int left_id = node_id + 1;
        const int right_id = left_id + count_nodes(mid - b);
        node.left = left_id;
        node.right = right_id;

        // 左右子樹的點分別位於 [b, mid) 和 [mid, e)，互不重疊 → 可以平行
        if (mode_ != BuildMode::Sequential && e - b >= TASK_MIN_POINTS) {
            #pragma omp task default(shared) firstprivate(b, mid, depth, left_id)
            build(b, mid, depth + 1, left_id);
            #pragma omp task default(shared) firstprivate(mid, e, depth, right_id)
            build(mid, e, depth + 1, right_id);
            #pragma omp taskwait
        } else {
            build(b, mid, depth + 1, left_id);
            build(mid, e, depth + 1, right_id);
        }
    }

    // ===================== 平行中位數選取（Floyd–Rivest 概念：兩個 pivot 夾住中位數）=====================
    // 效果同 std::nth_element(perm_[b, e), mid)：perm_[mid] 是中位數，左邊都 <=、右邊都 >=。
    //   1. 抽樣：從 [b, e) 隨機抽 SAMPLES 個點（固定 seed = SEED + b → 結果可重現），排序後取
    //      第 50% ± MARGIN（2%）位置的兩個值當 p_lo、p_hi
    //   2. 平行三分：每個 thread 掃自己那一段，數出 < p_lo、[p_lo, p_hi]、> p_hi 各幾個；
    //      prefix sum 後各自把點寫到 scratch_ 的正確位置（各類內部保持原順序），再複製回 perm_
    //   3. 確認中位數落在中間段：n_lo <= mid - b < n_lo + n_mid
    //   4. 是 → 只對中間那一小段做循序 nth_element；
    //      否（抽樣運氣不好）→ 對整段 [b, e) 退回原本的 nth_element（三分後的排列仍是合法輸入）
    // 呼叫端必須在 OpenMP parallel region 裡（taskloop 由整個 team 執行）
    static constexpr int SAMPLES = 4096;
    static constexpr double MARGIN = 0.02;   // ±1% 實測約 20% 退回；±2% 約 1%（見 README）
    static constexpr unsigned SEED = 20261206u;

    void par_nth_element(int b, int e, int mid, int axis) {
        const int n = e - b;
        auto key = [&](int i) { return coord(perm_[i], axis); };

        // 1. 抽樣（固定 seed）
        std::vector<float> smp(SAMPLES);
        std::mt19937 rng(SEED + (unsigned)b);
        std::uniform_int_distribution<int> U(b, e - 1);
        for (int i = 0; i < SAMPLES; ++i) smp[i] = key(U(rng));
        std::sort(smp.begin(), smp.end());
        const float p_lo = smp[(int)(SAMPLES * (0.5 - MARGIN))];
        const float p_hi = smp[(int)(SAMPLES * (0.5 + MARGIN))];
        auto cls = [&](int i) { const float v = key(i); return v < p_lo ? 0 : (v > p_hi ? 2 : 1); };

        // 2. 平行三分：每個 thread 一段
        const int nseg = std::max(1, omp_get_num_threads());
        std::vector<int> cnt(3 * (size_t)nseg, 0), off(3 * (size_t)nseg);
        auto seg_begin = [&](int s) { return b + (int)((long)n * s / nseg); };
        #pragma omp taskloop grainsize(1) default(shared)
        for (int s = 0; s < nseg; ++s) {
            int c[3] = {0, 0, 0};
            for (int i = seg_begin(s); i < seg_begin(s + 1); ++i) ++c[cls(i)];
            for (int k = 0; k < 3; ++k) cnt[3 * s + k] = c[k];
        }
        long tot[3] = {0, 0, 0};
        for (int s = 0; s < nseg; ++s)
            for (int k = 0; k < 3; ++k) tot[k] += cnt[3 * s + k];
        const int start[3] = {b, b + (int)tot[0], b + (int)(tot[0] + tot[1])};
        for (int k = 0; k < 3; ++k) {
            int run = start[k];
            for (int s = 0; s < nseg; ++s) { off[3 * s + k] = run; run += cnt[3 * s + k]; }
        }
        #pragma omp taskloop grainsize(1) default(shared)
        for (int s = 0; s < nseg; ++s) {
            int o[3] = {off[3 * s], off[3 * s + 1], off[3 * s + 2]};
            for (int i = seg_begin(s); i < seg_begin(s + 1); ++i) scratch_[o[cls(i)]++] = perm_[i];
        }
        #pragma omp taskloop grainsize(1) default(shared)
        for (int s = 0; s < nseg; ++s)
            std::copy(scratch_.begin() + seg_begin(s), scratch_.begin() + seg_begin(s + 1),
                      perm_.begin() + seg_begin(s));

        // 3. 中位數是否落在中間段
        auto cmp = [&](int a, int c) { return coord(a, axis) < coord(c, axis); };
        const long n_lo = tot[0], n_mid = tot[1];
        if (n_lo <= mid - b && mid - b < n_lo + n_mid) {
            // 4. 只對中間段做循序 nth_element
            std::nth_element(perm_.begin() + start[1], perm_.begin() + mid,
                             perm_.begin() + start[2], cmp);
        } else {
            // 抽樣沒夾到中位數 → 退回原本的 nth_element
            #pragma omp atomic
            ++par_select_fallbacks_;
            std::nth_element(perm_.begin() + b, perm_.begin() + mid, perm_.begin() + e, cmp);
        }
        #pragma omp atomic
        ++par_select_calls_;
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
    BuildMode mode_;
    std::vector<int> scratch_;   // ParSelect 三向切分用的暫存（各子樹範圍互不重疊）
    int par_select_calls_ = 0, par_select_fallbacks_ = 0;   // 統計：平行選取次數、退回次數
public:
    int par_select_calls() const { return par_select_calls_; }
    int par_select_fallbacks() const { return par_select_fallbacks_; }
};
