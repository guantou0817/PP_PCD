
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#include "kdtree.hpp"

// 計算依照目前 build() 切分方式所得到的預期最大深度
int expected_max_depth(int n, int leaf_size) {
    if (n <= leaf_size) {
        return 0;
    }

    const int left_size = n / 2;
    const int right_size = n - left_size;

    return 1 + std::max(
        expected_max_depth(left_size, leaf_size),
        expected_max_depth(right_size, leaf_size)
    );
}

bool test_case(int n, int leaf_size) {
    PointCloud pc = synthetic_cloud(n, 42);
    KDTree tree(pc, leaf_size);
    BruteForceKNN brute(pc);

    // 1. Check max_depth()
    const int expected_depth = expected_max_depth(n, leaf_size);
    const int actual_depth = tree.max_depth();

    bool depth_ok = actual_depth == expected_depth;

    // 2. Check kNN against brute force
    std::vector<int> k_values = {
        1,
        std::min(5, n),
        n
    };

    std::sort(k_values.begin(), k_values.end());
    k_values.erase(
        std::unique(k_values.begin(), k_values.end()),
        k_values.end()
    );

    int mismatches = 0;
    int total_queries = 0;

    std::vector<int> kd_idx(n);
    std::vector<int> brute_idx(n);
    std::vector<double> kd_dist(n);
    std::vector<double> brute_dist(n);

    for (int k : k_values) {
        // 每個點都作為 query
        for (int q = 0; q < n; ++q) {
            tree.knn(q, k, kd_idx.data(), kd_dist.data());
            brute.knn(q, k, brute_idx.data(), brute_dist.data());

            total_queries++;

            for (int i = 0; i < k; ++i) {
                if (kd_idx[i] != brute_idx[i] ||
                    std::abs(kd_dist[i] - brute_dist[i]) > 1e-6) {
                    mismatches++;
                }
            }
        }
    }

    // 3. Check subtree_ranges() covers all points exactly once
    auto ranges = tree.subtree_ranges(tree.max_depth());

    std::vector<int> coverage(n, 0);
    bool ranges_ok = true;

    for (const auto& r : ranges) {
        if (r.begin < 0 || r.end > n || r.begin >= r.end) {
            ranges_ok = false;
            continue;
        }

        for (int i = r.begin; i < r.end; ++i) {
            coverage[tree.perm()[i]]++;
        }
    }

    for (int count : coverage) {
        if (count != 1) {
            ranges_ok = false;
        }
    }

    const bool knn_ok = mismatches == 0;
    const bool all_ok = depth_ok && knn_ok && ranges_ok;

    std::cout
        << "N=" << n
        << ", leaf=" << leaf_size
        << " | depth=" << actual_depth
        << "/" << expected_depth
        << " | queries=" << total_queries
        << " | mismatches=" << mismatches
        << " | ranges=" << (ranges_ok ? "PASS" : "FAIL")
        << " | " << (all_ok ? "PASS" : "FAIL")
        << "\n";

    return all_ok;
}

int main() {
    const std::vector<int> point_counts = {
        1, 7, 15, 16, 17,
        31, 32, 33,
        63, 64, 65,
        127, 129
    };

    const std::vector<int> leaf_sizes = {
        1, 4, 16, 32
    };

    int total_cases = 0;
    int failed_cases = 0;

    std::cout << "========== KDTree Edge Tests ==========\n";

    for (int leaf_size : leaf_sizes) {
        for (int n : point_counts) {
            total_cases++;

            if (!test_case(n, leaf_size)) {
                failed_cases++;
            }
        }
    }

    std::cout << "\n========== Summary ==========\n";
    std::cout << "Total cases: " << total_cases << "\n";
    std::cout << "Failed cases: " << failed_cases << "\n";
    std::cout << "Overall: "
              << (failed_cases == 0 ? "PASS" : "FAIL")
              << "\n";

    return failed_cases == 0 ? 0 : 1;
}
