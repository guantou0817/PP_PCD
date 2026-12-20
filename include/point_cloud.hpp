
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

struct PointCloud {
    std::vector<float> x, y, z;
    int size() const { return static_cast<int>(x.size()); }
};

// Load WADS .bin: 4 float32 values per point (x, y, z, intensity).
// deduplicate=true preserves the original behavior.
// deduplicate=false keeps all points in their original order.
inline PointCloud load_bin(const std::string& path, bool deduplicate = true) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open " + path);
    }

    std::vector<float> raw;

    f.seekg(0, std::ios::end);
    const size_t bytes = static_cast<size_t>(f.tellg());
    f.seekg(0);

    if (bytes % (4 * sizeof(float)) != 0) {
        throw std::runtime_error("invalid .bin file size: " + path);
    }

    raw.resize(bytes / sizeof(float));
    f.read(reinterpret_cast<char*>(raw.data()),
            static_cast<std::streamsize>(bytes));

    if (!f) {
        throw std::runtime_error("failed to read " + path);
    }

    PointCloud pc;
    const size_t num_points = raw.size() / 4;

    pc.x.reserve(num_points);
    pc.y.reserve(num_points);
    pc.z.reserve(num_points);

    if (deduplicate) {
        struct Key {
            uint32_t v[4];

            bool operator==(const Key& o) const {
                return !std::memcmp(v, o.v, 16);
            }
        };

        struct Hash {
            size_t operator()(const Key& k) const {
                size_t h = 1469598103934665603ULL;
                for (uint32_t u : k.v) {
                    h ^= u;
                    h *= 1099511628211ULL;
                }
                return h;
            }
        };

        std::unordered_set<Key, Hash> seen;
        seen.reserve(num_points);

        for (size_t i = 0; i < raw.size(); i += 4) {
            float row[4] = {
                raw[i], raw[i + 1], raw[i + 2], raw[i + 3]
            };

            // Treat -0.0 and +0.0 as identical during deduplication.
            for (float& v : row) {
                if (v == 0.0f) {
                    v = 0.0f;
                }
            }

            Key k;
            std::memcpy(k.v, row, 16);

            if (!seen.insert(k).second) {
                continue;
            }

            pc.x.push_back(raw[i]);
            pc.y.push_back(raw[i + 1]);
            pc.z.push_back(raw[i + 2]);
        }
    } else {
        for (size_t i = 0; i < raw.size(); i += 4) {
            pc.x.push_back(raw[i]);
            pc.y.push_back(raw[i + 1]);
            pc.z.push_back(raw[i + 2]);
        }
    }

    return pc;
}

// Synthetic point cloud.
inline PointCloud synthetic_cloud(int n, unsigned seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(-30.f, 30.f), H(0.f, 3.f);
    std::normal_distribution<float> N(0.f, 0.3f);
    PointCloud pc;

    for (int i = 0; i < n; ++i) {
        float x, y, z;

        if (i % 20 == 0) {
            x = U(rng) * 0.3f;
            y = U(rng) * 0.3f;
            z = H(rng);
        } else if (i % 3 == 0) {
            x = 10 + N(rng);
            y = -5 + N(rng);
            z = H(rng);
        } else {
            x = U(rng);
            y = U(rng);
            z = -1.7f + 0.02f * N(rng);
        }

        pc.x.push_back(x);
        pc.y.push_back(y);
        pc.z.push_back(z);
    }

    return pc;
}

// Clustered synthetic point cloud.
inline PointCloud clustered_cloud(
    int n,
    unsigned seed = 42,
    int num_clusters = 8,
    float sigma = 1.0f
) {
    std::mt19937 rng(seed);

    std::uniform_real_distribution<float> center_dist(-20.f, 20.f);
    std::normal_distribution<float> normal(0.f, sigma);
    std::uniform_int_distribution<int> cluster_dist(0, num_clusters - 1);

    std::vector<float> cx(num_clusters);
    std::vector<float> cy(num_clusters);
    std::vector<float> cz(num_clusters);

    for (int c = 0; c < num_clusters; ++c) {
        cx[c] = center_dist(rng);
        cy[c] = center_dist(rng);
        cz[c] = center_dist(rng);
    }

    PointCloud pc;
    pc.x.reserve(n);
    pc.y.reserve(n);
    pc.z.reserve(n);

    for (int i = 0; i < n; ++i) {
        int c = cluster_dist(rng);

        pc.x.push_back(cx[c] + normal(rng));
        pc.y.push_back(cy[c] + normal(rng));
        pc.z.push_back(cz[c] + normal(rng));
    }

    return pc;
}
