
# Person 2 — KDTree and Workload Planning API

## 1. Overview

Person 2 provides KDTree construction, kNN search, region partitioning, workload estimation, SampleCache, and LPT-based workload assignment.

## 2. Required Headers

```cpp
#include "kdtree.hpp"
#include "regions.hpp"
#include "plans.hpp"
```

## 3. Main API

### KDTree

```cpp
KDTree tree(pc, 16);
```

Constructs a KDTree from the input PointCloud. The second argument specifies the leaf size.

### Region Partitioning

```cpp
std::vector<Region> regions = partition_regions(tree, threads);
```

Partitions the KDTree into regions for parallel processing.

### Workload Estimation

```cpp
auto W = estimate_workload(
    tree, regions, CostModel::NodeVisit,
    k, sample_ratio, &cache, 1, threads
);
```

Supports:
- `CostModel::Count`: estimates workload using region point counts.
- `CostModel::NodeVisit`: estimates workload using sampled KDTree node visits.

### Region Assignment

```cpp
auto assignment = assign_regions(W, threads);
```

Uses LPT scheduling to assign regions to threads.

### Execution Planning

```cpp
SampleCache cache;

ExecutionPlan plan = make_plan(
    config, tree, n, threads,
    *filter, sample_ratio, cache
);
```

Supports P1, P2, P2g, P3, P4, and P5.

P4 uses Count-based workload estimation.
P5 uses NodeVisit-based estimation and SampleCache.

## 4. Execution Example

```cpp
SampleCache cache;

KDTree tree(pc, 16);

ExecutionPlan plan = make_plan(
    "P5", tree, pc.size(), threads,
    *filter, 0.02, cache
);

RunResult result = parallel_denoise(
    *filter, tree, pc.size(), plan, threads
);
```

## 5. Important Notes

- `SampleCache` must remain alive while `ExecutionPlan` is being used.
- `KDTree` and `Filter` must remain alive during execution.
- `ExecutionPlan` stores a pointer to the external SampleCache.
- Build with C++17 and OpenMP support.

## 6. Current Verification

- KDTree kNN tests: PASS, 1,355 queries, 0 mismatches.
- KDTree edge tests: PASS, 52 cases.
- Region tests: PASS.
- Partition edge tests: PASS, 9 thread configurations.
- P5 integration test: PASS, mismatch = 0.
