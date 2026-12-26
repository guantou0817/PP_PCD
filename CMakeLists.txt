cmake_minimum_required(VERSION 3.16)
project(pcd_parallel CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(OpenMP REQUIRED)
add_executable(denoise src/main.cpp)
target_include_directories(denoise PRIVATE include)
# -ffp-contract=off：禁止把 x*x+y*y 合併成 FMA，DROR/DSOR 的 float32 range 才會和 numpy 逐位元相同
target_compile_options(denoise PRIVATE -O2 -Wall -Wextra -ffp-contract=off)
target_link_libraries(denoise PRIVATE OpenMP::OpenMP_CXX)

# ---------- 測試與分析程式（P2 的 KD-tree / 區域測試、P3 的分析工具） ----------
set(EXTRA_PROGRAMS
  test_kdtree test_kdtree_edges test_partition_edges test_regions          # 正確性測試（ctest）
  test_k_scaling test_leaf_scaling test_region_count test_scalability      # 參數 / 規模實驗
  test_thread_scaling test_workload_balance
  p3_build_cold p3_region_cost)                                            # 報告用的分析工具
foreach(prog ${EXTRA_PROGRAMS})
  add_executable(${prog} src/${prog}.cpp)
  target_include_directories(${prog} PRIVATE include)
  target_compile_options(${prog} PRIVATE -O2 -ffp-contract=off)
  target_link_libraries(${prog} PRIVATE OpenMP::OpenMP_CXX)
endforeach()

# ctest --test-dir build：KD-tree / 區域正確性 + 平行 vs 循序逐點一致性
enable_testing()
foreach(t test_kdtree test_kdtree_edges test_partition_edges test_regions)
  add_test(NAME ${t} COMMAND ${t})
endforeach()
add_test(NAME parallel_vs_sequential COMMAND ${CMAKE_SOURCE_DIR}/scripts/test_all.sh)
set_tests_properties(parallel_vs_sequential PROPERTIES ENVIRONMENT "BIN=$<TARGET_FILE:denoise>")
