
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "regions.hpp"

int main() {
    constexpr int N = 10000;
    constexpr int THREADS = 8;
    constexpr int K = 10;

    PointCloud pc = synthetic_cloud(N, 42);
    KDTree tree(pc, 16);

    std::cout << "========== Test Setup ==========\n";
    std::cout << "Points: " << N << "\n";
    std::cout << "Threads: " << THREADS << "\n";
    std::cout << "Max depth: " << tree.max_depth() << "\n\n";

    // ==================================================
    // 1. Test partition_regions()
    // ==================================================

    std::cout << "========== Test 1: partition_regions ==========\n";

    auto regions = partition_regions(tree, THREADS);

    std::vector<int> coverage(N, 0);
    int total_points = 0;

    bool valid_ranges = true;

    for (const auto& r : regions) {
        if (r.begin < 0 || r.end > N || r.begin >= r.end) {
            valid_ranges = false;
            continue;
        }

        total_points += r.end - r.begin;

        for (int i = r.begin; i < r.end; ++i) {
            int point_id = tree.perm()[i];
            coverage[point_id]++;
        }
    }

    int missing = 0;
    int duplicated = 0;

    for (int count : coverage) {
        if (count == 0) missing++;
        if (count > 1) duplicated++;
    }

    std::cout << "Region count: " << regions.size() << "\n";
    std::cout << "Total covered points: " << total_points << "\n";
    std::cout << "Missing points: " << missing << "\n";
    std::cout << "Duplicated points: " << duplicated << "\n";
    std::cout << "Valid ranges: " << (valid_ranges ? "YES" : "NO") << "\n";

    const bool partition_ok =
        valid_ranges &&
        missing == 0 &&
        duplicated == 0 &&
        total_points == N;

    std::cout << "Partition result: "
              << (partition_ok ? "PASS" : "FAIL") << "\n\n";

    // ==================================================
    // 2. Test estimate_workload()
    // ==================================================

    std::cout << "========== Test 2: estimate_workload ==========\n";

    // 2a. Count model
    auto count_workload = estimate_workload(
        tree,
        regions,
        CostModel::Count,
        K,
        0.1,
        nullptr
    );

    bool count_ok = count_workload.size() == regions.size();

    double count_sum = 0.0;

    for (size_t j = 0; j < regions.size(); ++j) {
        const double expected =
            regions[j].end - regions[j].begin;

        if (count_workload[j] != expected) {
            count_ok = false;
        }

        count_sum += count_workload[j];
    }

    std::cout << "[Count]\n";
    std::cout << "Total workload: " << count_sum << "\n";
    std::cout << "Expected: " << N << "\n";
    std::cout << "Result: " << (count_ok ? "PASS" : "FAIL") << "\n";

    // 2b. NodeVisit model
    SampleCache cache;

    auto visit_workload = estimate_workload(
        tree,
        regions,
        CostModel::NodeVisit,
        K,
        0.1,
        &cache,
        42
    );

    bool visit_ok = visit_workload.size() == regions.size();

    double visit_sum = 0.0;

    for (double w : visit_workload) {
        if (!std::isfinite(w) || w <= 0.0) {
            visit_ok = false;
        }

        visit_sum += w;
    }

    std::cout << "\n[NodeVisit]\n";
    std::cout << "Total workload: " << visit_sum << "\n";
    std::cout << "Sample cache k: " << cache.k << "\n";
    std::cout << "Cached points: "
              << std::count_if(
                     cache.slot.begin(),
                     cache.slot.end(),
                     [](int x) { return x >= 0; }
                 )
              << "\n";
    std::cout << "Cached distances: " << cache.dist.size() << "\n";

    // Check cache consistency
    int cache_errors = 0;

    for (int i = 0; i < N; ++i) {
        const double* d = cache.get(i);

        if (cache.slot[i] >= 0) {
            if (d == nullptr) {
                cache_errors++;
                continue;
            }

            for (int t = 0; t < K; ++t) {
                if (!std::isfinite(d[t]) || d[t] < 0.0) {
                    cache_errors++;
                }
            }
        }
    }

    if (cache_errors > 0) {
        visit_ok = false;
    }

    std::cout << "Cache errors: " << cache_errors << "\n";
    std::cout << "Result: " << (visit_ok ? "PASS" : "FAIL") << "\n\n";

    // ==================================================
    // 3. Test assign_regions()
    // ==================================================

    std::cout << "========== Test 3: assign_regions ==========\n";

    auto assignments = assign_regions(visit_workload, THREADS);

    std::vector<int> assignment_count(regions.size(), 0);
    std::vector<double> thread_load(THREADS, 0.0);

    bool assignment_ok = assignments.size() == THREADS;

    for (int t = 0; t < THREADS; ++t) {
        for (int region_id : assignments[t]) {
            if (region_id < 0 ||
                region_id >= (int)regions.size()) {
                assignment_ok = false;
                continue;
            }

            assignment_count[region_id]++;
            thread_load[t] += visit_workload[region_id];
        }
    }

    for (int count : assignment_count) {
        if (count != 1) {
            assignment_ok = false;
        }
    }

    std::cout << "Thread loads:\n";

    for (int t = 0; t < THREADS; ++t) {
        std::cout << "  Thread " << t
                  << ": " << thread_load[t]
                  << " (regions: " << assignments[t].size() << ")\n";
    }

    std::cout << "Assignment result: "
              << (assignment_ok ? "PASS" : "FAIL") << "\n\n";

    // ==================================================
    // Summary
    // ==================================================

    const bool all_ok =
        partition_ok &&
        count_ok &&
        visit_ok &&
        assignment_ok;

    std::cout << "========== Summary ==========\n";
    std::cout << "Partition: " << (partition_ok ? "PASS" : "FAIL") << "\n";
    std::cout << "Count: " << (count_ok ? "PASS" : "FAIL") << "\n";
    std::cout << "NodeVisit: " << (visit_ok ? "PASS" : "FAIL") << "\n";
    std::cout << "Assignment: " << (assignment_ok ? "PASS" : "FAIL") << "\n";
    std::cout << "Overall: " << (all_ok ? "PASS" : "FAIL") << "\n";

    return all_ok ? 0 : 1;
}
