
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#include "kdtree.hpp"
#include "neighbor_search.hpp"
#include "point_cloud.hpp"

int main() {
    // 產生測試點雲
    const int N = 10000;
    PointCloud pc = synthetic_cloud(N, 42);

    // 建立 KD-tree 與暴力搜尋參考
    KDTree tree(pc, 16);
    BruteForceKNN brute(pc);

    const std::vector<int> k_values = {1, 5, 10, 20, 50};

    int total_queries = 0;
    int total_mismatches = 0;
    long total_visits = 0;

    for (int k : k_values) {
        std::vector<int> kd_idx(k), brute_idx(k);
        std::vector<double> kd_dist(k), brute_dist(k);

        int mismatches = 0;
        long visits_sum = 0;

        // 固定間隔選取 query points
        for (int q = 0; q < N; q += 37) {
            int visits = 0;

            tree.knn_count<true>(
                q, k,
                kd_idx.data(),
                kd_dist.data(),
                visits
            );

            brute.knn(
                q, k,
                brute_idx.data(),
                brute_dist.data()
            );

            visits_sum += visits;
            ++total_queries;

            // 比較最近鄰 index 與距離
            for (int i = 0; i < k; ++i) {
                if (kd_idx[i] != brute_idx[i] ||
                    std::abs(kd_dist[i] - brute_dist[i]) > 1e-9) {

                    if (mismatches < 3) {
                        std::cout << "\n[MISMATCH]"
                                  << " q = " << q
                                  << ", k = " << k << '\n';

                        std::cout << "KD-tree:\n";
                        for (int j = 0; j < k; ++j) {
                            std::cout << "  idx = " << kd_idx[j]
                                      << ", dist = " << kd_dist[j] << '\n';
                        }

                        std::cout << "Brute-force:\n";
                        for (int j = 0; j < k; ++j) {
                            std::cout << "  idx = " << brute_idx[j]
                                      << ", dist = " << brute_dist[j] << '\n';
                        }
                    }

                    ++mismatches;
                    ++total_mismatches;
                    break;
                }
            }
        }

        const int query_count = (N + 36) / 37;
        const double avg_visits =
            static_cast<double>(visits_sum) / query_count;

        std::cout
            << "k = " << k
            << ", mismatches = " << mismatches
            << ", avg visits = " << avg_visits
            << '\n';

        total_visits += visits_sum;
    }

    std::cout << "\n========== Summary ==========\n";
    std::cout << "Total queries: " << total_queries << '\n';
    std::cout << "Total mismatches: " << total_mismatches << '\n';
    std::cout << "Average visits: "
              << static_cast<double>(total_visits) / total_queries
              << '\n';

    return total_mismatches == 0 ? 0 : 1;
}
