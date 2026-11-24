
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

#include "point_cloud.hpp"
#include "kdtree.hpp"
#include "regions.hpp"

struct TestResult {
    double prediction_ratio = 0.0;
    double estimated_imbalance = 0.0;
    double actual_imbalance = 0.0;
    double estimation_time_ms = 0.0;
};

double calculate_imbalance(const std::vector<double>& values) {
    double min_v = *std::min_element(values.begin(), values.end());
    double max_v = *std::max_element(values.begin(), values.end());
    double avg_v = std::accumulate(
        values.begin(), values.end(), 0.0
    ) / values.size();

    return (max_v - min_v) / avg_v * 100.0;
}

TestResult run_test(
    const KDTree& tree,
    const std::vector<Region>& regions,
    double sample_ratio,
    int K,
    int THREADS,
    int seed
) {
    TestResult result;

    // Create a fresh cache for every repetition.
    SampleCache cache;

    // Measure workload estimation only.
    auto start = std::chrono::steady_clock::now();

    auto estimated = estimate_workload(
        tree, regions,
        CostModel::NodeVisit,
        K, sample_ratio,
        &cache, seed
    );

    auto end = std::chrono::steady_clock::now();

    result.estimation_time_ms =
        std::chrono::duration<double, std::milli>(
            end - start
        ).count();

    // Assign regions using LPT.
    auto assignments = assign_regions(estimated, THREADS);

    // Measure actual node visits for every point.
    std::vector<double> actual(regions.size(), 0.0);

    std::vector<int> indices(K);
    std::vector<double> distances(K);

    for (size_t r = 0; r < regions.size(); ++r) {
        for (int i = regions[r].begin; i < regions[r].end; ++i) {
            int q = tree.perm()[i];
            int visits = 0;

            tree.knn_count<true>(
                q, K,
                indices.data(),
                distances.data(),
                visits
            );

            actual[r] += visits;
        }
    }

    // Aggregate workload per thread.
    std::vector<double> thread_estimated(THREADS, 0.0);
    std::vector<double> thread_actual(THREADS, 0.0);

    for (int t = 0; t < THREADS; ++t) {
        for (int r : assignments[t]) {
            thread_estimated[t] += estimated[r];
            thread_actual[t] += actual[r];
        }
    }

    double total_estimated = std::accumulate(
        estimated.begin(), estimated.end(), 0.0
    );

    double total_actual = std::accumulate(
        actual.begin(), actual.end(), 0.0
    );

    result.prediction_ratio =
        total_estimated / total_actual * 100.0;

    result.estimated_imbalance =
        calculate_imbalance(thread_estimated);

    result.actual_imbalance =
        calculate_imbalance(thread_actual);

    return result;
}

void print_summary(
    double ratio,
    const std::vector<TestResult>& results
) {
    auto mean = [&](auto getter) {
        double sum = 0.0;
        for (const auto& r : results) {
            sum += getter(r);
        }
        return sum / results.size();
    };

    auto stddev = [&](auto getter) {
        double avg = mean(getter);
        double sum_sq = 0.0;

        for (const auto& r : results) {
            double diff = getter(r) - avg;
            sum_sq += diff * diff;
        }

        return std::sqrt(sum_sq / results.size());
    };

    std::cout << "\nSample ratio: " << ratio << "\n";

    std::cout << "Prediction ratio : "
              << mean([](const TestResult& r) {
                     return r.prediction_ratio;
                 })
              << " +/- "
              << stddev([](const TestResult& r) {
                     return r.prediction_ratio;
                 })
              << "%\n";

    std::cout << "Estimated imbalance: "
              << mean([](const TestResult& r) {
                     return r.estimated_imbalance;
                 })
              << " +/- "
              << stddev([](const TestResult& r) {
                     return r.estimated_imbalance;
                 })
              << "%\n";

    std::cout << "Actual imbalance   : "
              << mean([](const TestResult& r) {
                     return r.actual_imbalance;
                 })
              << " +/- "
              << stddev([](const TestResult& r) {
                     return r.actual_imbalance;
                 })
              << "%\n";

    std::cout << "Estimation time     : "
              << mean([](const TestResult& r) {
                     return r.estimation_time_ms;
                 })
              << " +/- "
              << stddev([](const TestResult& r) {
                     return r.estimation_time_ms;
                 })
              << " ms\n";
}

int main() {
    constexpr int N = 10000;
    constexpr int K = 10;
    constexpr int THREADS = 8;
    constexpr int REPEATS = 10;
    constexpr int SEED = 42;

    const std::vector<double> ratios = {
        0.5, 1.0
    };

    auto pc = synthetic_cloud(N, SEED);
    KDTree tree(pc, 16);

    auto regions = partition_regions(tree, THREADS);

    std::cout << std::fixed << std::setprecision(3);

    std::cout << "========== Repeated Workload Test ==========\n";
    std::cout << "Points: " << N
              << " | Regions: " << regions.size()
              << " | Threads: " << THREADS
              << " | K: " << K
              << " | Repeats: " << REPEATS
              << "\n";

    for (double ratio : ratios) {
        std::vector<TestResult> results;

        std::cout << "\nRunning sample ratio "
                  << ratio << "...\n";

        for (int i = 0; i < REPEATS; ++i) {
            auto result = run_test(
                tree, regions,
                ratio, K, THREADS, SEED
            );

            results.push_back(result);

            std::cout << "Run " << (i + 1)
                      << " | Time="
                      << result.estimation_time_ms
                      << " ms"
                      << " | Prediction="
                      << result.prediction_ratio
                      << "%"
                      << " | Actual imbalance="
                      << result.actual_imbalance
                      << "%\n";
        }

        print_summary(ratio, results);
    }

    return 0;
}
