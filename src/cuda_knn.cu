// ===================== Person 3：CUDA 暴力法 kNN =====================
#include "cuda_knn.hpp"
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#define CUDA_CHECK(call)                                                                      \
    do {                                                                                      \
        cudaError_t e_ = (call);                                                              \
        if (e_ != cudaSuccess)                                                                \
            throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e_) + " @ " + \
                                     __FILE__ + ":" + std::to_string(__LINE__));              \
    } while (0)

namespace {

constexpr int BLOCK = 128;   // 一個 block 的 thread 數 = 一個 tile 的點數

// 與 CPU（BruteForceKNN）完全相同的 double 距離平方：
// dx = (double)x_j - (double)x_q（float 相減轉 double 是精確的），
// (dx*dx + dy*dy) + dz*dz，每一步都單獨捨入（不合成 FMA）
__device__ __forceinline__ double d2_exact(float4 a, float4 b) {
    const double dx = (double)b.x - (double)a.x;
    const double dy = (double)b.y - (double)a.y;
    const double dz = (double)b.z - (double)a.z;
    return __dadd_rn(__dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy)), __dmul_rn(dz, dz));
}

// 在已排序（由小到大）的 KMAX 個候選中插入 d；陣列大小是編譯期常數，unroll 後全在暫存器
template <typename T, int KMAX>
__device__ __forceinline__ void insert(T (&bd)[KMAX], int (&bi)[KMAX], T d, int j) {
    if (!(d < bd[KMAX - 1])) return;
    bd[KMAX - 1] = d; bi[KMAX - 1] = j;
#pragma unroll
    for (int s = KMAX - 1; s > 0; --s) {
        if (bd[s] < bd[s - 1]) {
            T t = bd[s]; bd[s] = bd[s - 1]; bd[s - 1] = t;
            int u = bi[s]; bi[s] = bi[s - 1]; bi[s - 1] = u;
        }
    }
}

// FP64：直接選出前 KMAX 個（KMAX >= k），輸出前 k 個
// FP32：用 float 選前 KMAX 個（KMAX >= k + 4 的候選），再用 double 重算後排序取前 k 個
template <bool FP64, int KMAX>
__global__ void knn_kernel(const float4* __restrict__ pts, int n, int k, double* __restrict__ out) {
    using T = typename std::conditional<FP64, double, float>::type;
    __shared__ float4 tile[BLOCK];
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 p = q < n ? pts[q] : make_float4(0.f, 0.f, 0.f, 0.f);

    T bd[KMAX]; int bi[KMAX];
#pragma unroll
    for (int s = 0; s < KMAX; ++s) { bd[s] = FP64 ? (T)DBL_MAX : (T)FLT_MAX; bi[s] = -1; }

    for (int base = 0; base < n; base += BLOCK) {
        const int j = base + threadIdx.x;
        if (j < n) tile[threadIdx.x] = pts[j];
        __syncthreads();
        const int m = min(BLOCK, n - base);
        if (q < n) {
            for (int t = 0; t < m; ++t) {
                const float4 c = tile[t];
                T d;
                if (FP64) d = (T)d2_exact(p, c);
                else {
                    const float dx = c.x - p.x, dy = c.y - p.y, dz = c.z - p.z;
                    d = (T)(dx * dx + dy * dy + dz * dz);
                }
                insert<T, KMAX>(bd, bi, d, base + t);
            }
        }
        __syncthreads();
    }
    if (q >= n) return;

    if (FP64) {
        for (int s = 0; s < k; ++s) out[(size_t)q * k + s] = sqrt((double)bd[s]);
    } else {
        // 用 double 重算候選，排序後取前 k 個
        double rd[KMAX]; int ri[KMAX];
#pragma unroll
        for (int s = 0; s < KMAX; ++s) { rd[s] = DBL_MAX; ri[s] = -1; }
#pragma unroll
        for (int s = 0; s < KMAX; ++s)
            if (bi[s] >= 0) insert<double, KMAX>(rd, ri, d2_exact(p, pts[bi[s]]), bi[s]);
        for (int s = 0; s < k; ++s) out[(size_t)q * k + s] = sqrt(rd[s]);
    }
}

template <bool FP64>
void launch(const float4* d_pts, int n, int k, double* d_out) {
    const int need = FP64 ? k : k + 4;   // FP32 多留幾個候選，降低「接近相等距離」選錯的機率
    const dim3 grid((n + BLOCK - 1) / BLOCK), block(BLOCK);
    if (need <= 4)       knn_kernel<FP64, 4><<<grid, block>>>(d_pts, n, k, d_out);
    else if (need <= 8)  knn_kernel<FP64, 8><<<grid, block>>>(d_pts, n, k, d_out);
    else if (need <= 16) knn_kernel<FP64, 16><<<grid, block>>>(d_pts, n, k, d_out);
    else                 knn_kernel<FP64, 32><<<grid, block>>>(d_pts, n, k, d_out);   // k <= 32 已檢查
}

}  // namespace

bool cuda_init(char* name_buf, int buf_len) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return false;
    if (cudaFree(nullptr) != cudaSuccess) return false;   // 建立 context
    if (name_buf && buf_len > 0) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            std::strncpy(name_buf, prop.name, buf_len - 1);
            name_buf[buf_len - 1] = 0;
        }
    }
    return true;
}

void cuda_knn_all(const float* x, const float* y, const float* z, int n, int k, bool fp64,
                  double* dist, GpuKnnTiming* timing) {
    if (k > 32) throw std::runtime_error("cuda_knn_all: k > 32 not supported");
    std::vector<float4> h(n);
    for (int i = 0; i < n; ++i) h[i] = make_float4(x[i], y[i], z[i], 0.f);

    float4* d_pts = nullptr; double* d_out = nullptr;
    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3));
    CUDA_CHECK(cudaMalloc(&d_pts, sizeof(float4) * n));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(double) * (size_t)n * k));

    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(d_pts, h.data(), sizeof(float4) * n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e1));
    if (fp64) launch<true>(d_pts, n, k, d_out);
    else      launch<false>(d_pts, n, k, d_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e2));
    CUDA_CHECK(cudaMemcpy(dist, d_out, sizeof(double) * (size_t)n * k, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e3));
    CUDA_CHECK(cudaEventSynchronize(e3));

    if (timing) {
        float ms;
        cudaEventElapsedTime(&ms, e0, e1); timing->h2d = ms * 1e-3;
        cudaEventElapsedTime(&ms, e1, e2); timing->kernel = ms * 1e-3;
        cudaEventElapsedTime(&ms, e2, e3); timing->d2h = ms * 1e-3;
    }
    cudaFree(d_pts); cudaFree(d_out);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
}
