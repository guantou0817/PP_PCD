#pragma once
// ===================== Person 3：CUDA kNN（與 OpenMP 版本比較用）=====================
// 目前還沒有 KD-tree，GPU 用暴力法：每個 CUDA thread 負責一個查詢點，
// 點雲以 tile 為單位載入 shared memory，每個 thread 在暫存器裡維護最近的 k 個。
//   fp64 = true ：距離用 double 計算（關閉 FMA，計算順序同 CPU）→ 與 CPU 版逐點相同
//   fp64 = false：用 float 選出 k 個鄰居，再用 double 重算這 k 個距離（快，接近相等距離時可能選到不同點）

struct GpuKnnTiming {
    double h2d = 0, kernel = 0, d2h = 0;   // 秒
    double total() const { return h2d + kernel + d2h; }
};

// 初始化 CUDA context（第一次呼叫很慢，量測前先呼叫）；回傳 false 表示沒有可用的 GPU
bool cuda_init(char* name_buf = nullptr, int buf_len = 0);

// 對全部 n 個點查 k 近鄰（含自己）：dist[i*k + t] 由近到遠，單位為距離（不是平方）
// k 上限 32
void cuda_knn_all(const float* x, const float* y, const float* z, int n, int k, bool fp64,
                  double* dist, GpuKnnTiming* timing);
