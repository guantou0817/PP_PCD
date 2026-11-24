
#include <iostream>
#include <vector>

#include "regions.hpp"

int main() {
    constexpr int N = 10000;

    PointCloud pc = synthetic_cloud(N, 42);
    KDTree tree(pc, 16);

    const std::vector<int> thread_counts = {
        1, 2, 3, 4, 8, 16, 32, 64, 128
    };

    std::cout << "========== Partition Edge Tests ==========\n";

    int failed = 0;

    for (int threads : thread_counts) {
        auto regions = partition_regions(tree, threads);

        std::vector<int> coverage(N, 0);
        bool valid = true;
        int total_points = 0;

        for (const auto& r : regions) {
            if (r.begin < 0 || r.end > N || r.begin >= r.end) {
                valid = false;
                continue;
            }

            total_points += r.end - r.begin;

            for (int i = r.begin; i < r.end; ++i) {
                coverage[tree.perm()[i]]++;
            }
        }

        for (int count : coverage) {
            if (count != 1) {
                valid = false;
            }
        }

        if (total_points != N) {
            valid = false;
        }

        std::cout
            << "Threads=" << threads
            << " | Regions=" << regions.size()
            << " | Points=" << total_points
            << " | " << (valid ? "PASS" : "FAIL")
            << "\n";

        if (!valid) {
            failed++;
        }
    }

    std::cout << "\nFailed cases: " << failed << "\n";
    std::cout << "Overall: " << (failed == 0 ? "PASS" : "FAIL") << "\n";

    return failed == 0 ? 0 : 1;
}
