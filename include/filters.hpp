#pragma once
// ===== Filter 介面（Person 1 與 Person 3 的約定）=====
// Person 1 負責實作四種濾波；Person 3 只透過這個介面呼叫，決定「哪個 thread 處理哪些點」。
// 參數與判斷式對齊參考程式 pointcloud_filters.py + filter_analysis.py。
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include "neighbor_search.hpp"

// 與 numpy 的 np.linalg.norm(float32 陣列, axis=1) 逐位元相同：float 相加 (x²+y²)+z² 再 sqrtf
inline float range_xy_f32(const PointCloud& pc, int i) {
    const float x = pc.x[i], y = pc.y[i];
    return std::sqrt(x * x + y * y);
}
inline float range_xyz_f32(const PointCloud& pc, int i) {
    const float x = pc.x[i], y = pc.y[i], z = pc.z[i];
    return std::sqrt(x * x + y * y + z * z);
}

class Filter {
public:
    virtual ~Filter() = default;
    // 單點：需要查幾個鄰居（含自己）
    virtual int k() const = 0;
    // 第一輪：用第 i 點的 kNN 距離算出它的值
    //   ROR/DROR → 第 K 近鄰距離；SOR/DSOR → 去掉自己後的平均鄰居距離
    virtual double compute(int i, const double* dist) const = 0;
    // 是否需要全域統計（SOR/DSOR 為 true，要兩階段）
    virtual bool needs_global_stats() const = 0;
    // 由全域 sum、sq_sum、n 算門檻（PCL 公式，變異數除以 n-1）
    virtual double global_threshold(double /*sum*/, double /*sq_sum*/, long /*n*/) const { return 0.0; }
    // 第二輪（或單階段時直接）判斷：1 = 保留，0 = 刪除
    virtual uint8_t decide(int i, double value, double global_thr) const = 0;
    virtual std::string name() const = 0;
};

// ---- ROR：第 K 近鄰距離 < radius ----
class ROR : public Filter {
public:
    ROR(double radius = 0.25, int min_neighbour = 3) : r_(radius), m_(min_neighbour) {}
    int k() const override { return m_ + 1; }
    double compute(int, const double* d) const override { return d[m_]; }
    bool needs_global_stats() const override { return false; }
    uint8_t decide(int, double v, double) const override { return v < r_; }
    std::string name() const override { return "ror"; }
private:
    double r_; int m_;
};

// ---- DROR：半徑 = 3 × 水平距離 × 方位角（弧度），上限 10 ----
class DROR : public Filter {
public:
    DROR(const PointCloud& pc, double mul = 3, double az_deg = 0.4, int min_neighbour = 3,
         double min_r = 0, double max_r = 10)
        : pc_(pc), mul_(mul), az_(az_deg * 3.14159265358979323846 / 180.0), m_(min_neighbour), minr_(min_r), maxr_(max_r) {}
    int k() const override { return m_ + 1; }
    double compute(int, const double* d) const override { return d[m_]; }
    bool needs_global_stats() const override { return false; }
    uint8_t decide(int i, double v, double) const override {
        // 參考程式的 range 是 np.linalg.norm(float32)，半徑整條都在 float32 算；
        // 這裡刻意用 float 模擬同樣的捨入，才能在門檻邊界的點也逐點一致（需 -ffp-contract=off）
        const float range = range_xy_f32(pc_, i);                                       // 只算 xy
        float r = (float)mul_ * range;
        r = r * (float)az_;
        if (minr_ > 0 && r < (float)minr_) r = (float)minr_;
        if (maxr_ < 100 && r > (float)maxr_) r = (float)maxr_;
        return v < (double)r;
    }
    std::string name() const override { return "dror"; }
private:
    const PointCloud& pc_; double mul_, az_; int m_; double minr_, maxr_;
};

// ---- SOR / DSOR 共用：平均鄰居距離 + 全域統計 ----
class StatFilterBase : public Filter {
public:
    StatFilterBase(int num_neighbour, double std_mul) : n_(num_neighbour), s_(std_mul) {}
    int k() const override { return n_ + 1; }
    double compute(int, const double* d) const override {
        double sum = 0;
        for (int t = 1; t <= n_; ++t) sum += d[t];   // 去掉 d[0]（自己）
        return sum / n_;
    }
    bool needs_global_stats() const override { return true; }
    double global_threshold(double sum, double sq_sum, long n) const override {
        double mean = sum / n;
        double var = (sq_sum - sum * sum / n) / (n - 1);
        return mean + s_ * std::sqrt(var);
    }
protected:
    int n_; double s_;
};

class SOR : public StatFilterBase {
public:
    SOR(int num_neighbour = 3, double std_mul = 0.01) : StatFilterBase(num_neighbour, std_mul) {}
    uint8_t decide(int, double v, double thr) const override { return v < thr; }
    std::string name() const override { return "sor"; }
};

class DSOR : public StatFilterBase {
public:
    DSOR(const PointCloud& pc, int num_neighbour = 3, double std_mul = 0.01, double range_mul = 0.05)
        : StatFilterBase(num_neighbour, std_mul), pc_(pc), rm_(range_mul) {}
    uint8_t decide(int i, double v, double thr) const override {
        const double range = range_xyz_f32(pc_, i);   // 3D，float32（同參考程式）
        return v < thr * rm_ * range;
    }
    std::string name() const override { return "dsor"; }
private:
    const PointCloud& pc_; double rm_;
};

inline std::unique_ptr<Filter> make_filter(const std::string& name, const PointCloud& pc) {
    if (name == "ror")  return std::make_unique<ROR>();
    if (name == "sor")  return std::make_unique<SOR>();
    if (name == "dror") return std::make_unique<DROR>(pc);
    if (name == "dsor") return std::make_unique<DSOR>(pc);
    throw std::runtime_error("unknown filter: " + name);
}
