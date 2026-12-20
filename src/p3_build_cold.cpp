// P3 分析：建樹的冷啟動成本（程式第一次進入 OpenMP 平行區域前後）
// g++ -std=c++17 -O2 -fopenmp -Iinclude src/p3_build_cold.cpp -o p3_build_cold
// ./p3_build_cold <frame.bin> <threads> <warm 0|1> <seq|par>   → 印出建樹時間（ms）
#include "point_cloud.hpp"
#include "kdtree.hpp"
#include <cstdio>
int main(int argc,char**argv){
  int T=atoi(argv[2]); int warm=atoi(argv[3]); BuildMode m = std::string(argv[4])=="seq"?BuildMode::Sequential:BuildMode::ParSelect;
  PointCloud pc=load_bin(argv[1]);
  if(warm){
    #pragma omp parallel num_threads(T)
    { volatile int x=0; (void)x; }
  }
  double t=omp_get_wtime(); KDTree tr(pc,16,T,m); printf("%.1f\n",(omp_get_wtime()-t)*1e3);
}
