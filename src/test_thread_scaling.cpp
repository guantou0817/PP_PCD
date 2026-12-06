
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

constexpr int N = 100000;
constexpr int K = 10;
constexpr int LEAF_SIZE = 16;
constexpr int REPEATS = 10;
constexpr int SEED = 42;
constexpr double SAMPLE_RATIO = 0.5;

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

double calculate_mean(const std::vector<double>& values) {
    return std::accumulate(
        values.begin(), values.end(), 0.0
    ) / values.size();
}

double calculate_stddev(const std::vector<double>& values) {
    double mean = calculate_mean(values);
    double sum_sq = 0.0;

    for (double value : values) {
        double diff = value - mean;
        sum_sq += diff * diff;
    }

    return std::sqrt(sum_sq / values.size());
}

int main() {
    const std::vector<int> thread_counts = {
        1, 2, 4, 8, 16, 32
    };

    std::cout << std::fixed << std::setprecision(3);

    std::cout << "========== Thread Scaling Test ==========\n";
    std::cout << "Points: " << N
              << " | K: " << K
              << " | Leaf Size: " << LEAF_SIZE
              << " | Sample Ratio: " << SAMPLE_RATIO
              << " | Repeats: " << REPEATS
              << "\n\n";

    // Generate the same point cloud for all thread configurations.
    auto pc = synthetic_cloud(N, SEED);
    KDTree tree(pc, LEAF_SIZE);

    for (int THREADS : thread_counts) {
        std::cout << "========================================\n";
        std::cout << "Testing Threads = " << THREADS << "\n";
        std::cout << "========================================\n";

        // 1. Partition KDTree according to thread count.
        auto regions = partition_regions(tree, THREADS);

        // 2. Calculate actual node visits once.
        std::vector<double> actual(regions.size(), 0.0);

        std::vector<int> indices(K);
        std::vector<double> distances(K);

        auto actual_start = std::chrono::steady_clock::now();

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

        auto actual_end = std::chrono::steady_clock::now();

        double actual_time_ms =
            std::chrono::duration<double, std::milli>(
                actual_end - actual_start
            ).count();

        double total_actual = std::accumulate(
            actual.begin(), actual.end(), 0.0
        );

        // 3. Repeat workload estimation and LPT assignment.
        std::vector<TestResult> results;

        for (int rep = 0; rep < REPEATS; ++rep) {
            SampleCache cache;

            // Only measure workload estimation.
            auto start = std::chrono::steady_clock::now();

            auto estimated = estimate_workload(
                tree, regions,
                CostModel::NodeVisit,
                K, SAMPLE_RATIO,
                &cache, SEED
            );

            auto end = std::chrono::steady_clock::now();

            TestResult result;

            result.estimation_time_ms =
                std::chrono::duration<double, std::milli>(
                    end - start
                ).count();

            // 4. Assign regions using LPT.
            auto assignments = assign_regions(
                estimated, THREADS
            );

            std::vector<double> thread_estimated(
                THREADS, 0.0
            );

            std::vector<double> thread_actual(
                THREADS, 0.0
            );

            for (int t = 0; t < THREADS; ++t) {
                for (int r : assignments[t]) {
                    thread_estimated[t] += estimated[r];
                    thread_actual[t] += actual[r];
                }
            }

            double total_estimated = std::accumulate(
                estimated.begin(), estimated.end(), 0.0
            );

            result.prediction_ratio =
                total_estimated / total_actual * 100.0;

            result.estimated_imbalance =
                calculate_imbalance(thread_estimated);

            result.actual_imbalance =
                calculate_imbalance(thread_actual);

            results.push_back(result);

            std::cout << "Run " << (rep + 1)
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

        // 5. Summarize results.
        std::vector<double> times;
        std::vector<double> predictions;
        std::vector<double> estimated_imbalances;
        std::vector<double> actual_imbalances;

        for (const auto& r : results) {
            times.push_back(r.estimation_time_ms);
            predictions.push_back(r.prediction_ratio);
            estimated_imbalances.push_back(
                r.estimated_imbalance
            );
            actual_imbalances.push_back(
                r.actual_imbalance
            );
        }

        std::cout << "\n--- Summary (Threads = "
                  << THREADS << ") ---\n";

        std::cout << "Regions             : "
                  << regions.size() << "\n";

        std::cout << "Total actual visits : "
                  << total_actual << "\n";

        std::cout << "Actual search time  : "
                  << actual_time_ms << " ms\n";

        std::cout << "Prediction ratio    : "
                  << calculate_mean(predictions)
                  << " +/- "
                  << calculate_stddev(predictions)
                  << "%\n";

        std::cout << "Estimated imbalance : "
                  << calculate_mean(estimated_imbalances)
                  << " +/- "
                  << calculate_stddev(estimated_imbalances)
                  << "%\n";

        std::cout << "Actual imbalance    : "
                  << calculate_mean(actual_imbalances)
                  << " +/- "
                  << calculate_stddev(actual_imbalances)
                  << "%\n";

        std::cout << "Estimation time     : "
                  << calculate_mean(times)
                  << " +/- "
                  << calculate_stddev(times)
                  << " ms\n\n";
    }

    std::cout << "========== Thread Scaling Test Finished ==========\n";

    return 0;
}
