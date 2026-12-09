#pragma once
// ===== 點雲資料（Person 1 負責讀檔；這裡先放可用的版本）=====
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

struct PointCloud {
    std::vector<float> x, y, z;   // SoA，依「原始掃描順序」存放
    int size() const { return static_cast<int>(x.size()); }
};

// 讀 WADS 的 .bin（float32 × 4：x, y, z, intensity）
// 去掉重複點，但保留第一次出現的順序（等同 np.unique(..., return_index) 再排序回去）
inline PointCloud load_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<float> raw;
    f.seekg(0, std::ios::end);
    size_t bytes = f.tellg(); f.seekg(0);
    raw.assign(bytes / sizeof(float), 0.f);
    f.read(reinterpret_cast<char*>(raw.data()), bytes);

    struct Key { uint32_t v[4]; bool operator==(const Key& o) const { return !std::memcmp(v, o.v, 16); } };
    struct Hash { size_t operator()(const Key& k) const {
        size_t h = 1469598103934665603ULL;
        for (uint32_t u : k.v) { h ^= u; h *= 1099511628211ULL; }
        return h; } };
    std::unordered_set<Key, Hash> seen;
    PointCloud pc;
    for (size_t i = 0; i + 3 < raw.size(); i += 4) {
        float row[4] = {raw[i], raw[i + 1], raw[i + 2], raw[i + 3]};
        for (float& v : row) if (v == 0.0f) v = 0.0f;   // -0.0 視為 0.0（np.unique 以數值比較）
        Key k; std::memcpy(k.v, row, 16);
        if (!seen.insert(k).second) continue;          // 重複點跳過
        pc.x.push_back(raw[i]); pc.y.push_back(raw[i + 1]); pc.z.push_back(raw[i + 2]);
    }
    return pc;
}

// 沒有資料時用的合成點雲：地面 + 幾個物體 + 稀疏的「雪花」雜訊
inline PointCloud synthetic_cloud(int n, unsigned seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(-30.f, 30.f), H(0.f, 3.f);
    std::normal_distribution<float> N(0.f, 0.3f);
    PointCloud pc;
    for (int i = 0; i < n; ++i) {
        float x, y, z;
        if (i % 20 == 0) { x = U(rng) * 0.3f; y = U(rng) * 0.3f; z = H(rng); }  // 雪花：近處、稀疏
        else if (i % 3 == 0) { x = 10 + N(rng); y = -5 + N(rng); z = H(rng); } // 物體
        else { x = U(rng); y = U(rng); z = -1.7f + 0.02f * N(rng); }            // 地面
        pc.x.push_back(x); pc.y.push_back(y); pc.z.push_back(z);
    }
    return pc;
}
