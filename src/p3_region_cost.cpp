// P3 分析：每個區域的實際 kNN 時間 vs P4/P5 的估計，並模擬 LPT / 動態分配的 λ（不含執行期干擾）
// g++ -std=c++17 -O2 -fopenmp -Iinclude src/p3_region_cost.cpp -o p3_region_cost
// ./p3_region_cost data/wads/11/velodyne/039498.bin    或    ./p3_region_cost syn 200000
#include "point_cloud.hpp"
#include "kdtree.hpp"
#include "regions.hpp"
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <queue>
double corr(const std::vector<double>& a,const std::vector<double>& b){
  double ma=0,mb=0; int n=a.size(); for(int i=0;i<n;i++){ma+=a[i];mb+=b[i];} ma/=n; mb/=n;
  double s=0,sa=0,sb=0; for(int i=0;i<n;i++){s+=(a[i]-ma)*(b[i]-mb);sa+=(a[i]-ma)*(a[i]-ma);sb+=(b[i]-mb)*(b[i]-mb);} return s/std::sqrt(sa*sb);}
double lam_assign(const std::vector<std::vector<int>>& as,const std::vector<double>& c){
  std::vector<double> L; for(auto& v:as){double s=0; for(int j:v) s+=c[j]; L.push_back(s);}
  double mx=*std::max_element(L.begin(),L.end()), mean=std::accumulate(L.begin(),L.end(),0.0)/L.size(); return mx/mean;}
double lam_dynamic(const std::vector<double>& c,int T){ // 依序拿：誰先閒誰拿下一個
  std::priority_queue<double,std::vector<double>,std::greater<double>> h; for(int t=0;t<T;t++) h.push(0);
  std::vector<double> fin; for(double x:c){double t=h.top();h.pop();h.push(t+x);} 
  while(!h.empty()){fin.push_back(h.top());h.pop();}
  double mx=*std::max_element(fin.begin(),fin.end()), mean=std::accumulate(c.begin(),c.end(),0.0)/T; return mx/mean;}
int main(int argc,char**argv){
  PointCloud pc = std::string(argv[1])=="syn" ? synthetic_cloud(atoi(argv[2])) : load_bin(argv[1]);
  const int T=8, k=4; KDTree tree(pc,16,T);
  auto R = partition_regions(tree,T,16); int M=R.size();
  std::vector<double> act(M,1e30); std::vector<int> idx(k); std::vector<double> dist(k);
  for(int rep=0;rep<5;rep++) for(int j=0;j<M;j++){ double t=omp_get_wtime();
    for(int p=R[j].begin;p<R[j].end;p++) tree.knn(tree.perm()[p],k,idx.data(),dist.data());
    act[j]=std::min(act[j],omp_get_wtime()-t);}
  SampleCache c4,c5;
  auto W4=estimate_workload(tree,R,CostModel::Count,k,0.02,&c4,1,T);
  auto W5=estimate_workload(tree,R,CostModel::NodeVisit,k,0.02,&c5,1,T);
  double mean=std::accumulate(act.begin(),act.end(),0.0)/M, sd=0; for(double x:act) sd+=(x-mean)*(x-mean); sd=std::sqrt(sd/M);
  double mx=*std::max_element(act.begin(),act.end()), mn=*std::min_element(act.begin(),act.end());
  printf("n=%d M=%d  region time: CV=%.3f max/mean=%.2f max/min=%.2f\n",pc.size(),M,sd/mean,mx/mean,mx/mn);
  printf("  corr(actual,W_P4=N)=%.3f  corr(actual,W_P5)=%.3f\n",corr(act,W4),corr(act,W5));
  printf("  simulated lambda (no runtime noise): P4-LPT=%.3f  P5-LPT=%.3f  oracle-LPT=%.3f  dynamic(KD order)=%.3f  static 1/T contiguous=%.3f\n",
    lam_assign(assign_regions(W4,T),act), lam_assign(assign_regions(W5,T),act), lam_assign(assign_regions(act,T),act), lam_dynamic(act,T),
    [&]{std::vector<std::vector<int>> a(T); for(int j=0;j<M;j++) a[(long)j*T/M].push_back(j); return lam_assign(a,act);}());
}
