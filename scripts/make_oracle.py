"""Person 1：用參考論文的 Python 濾波產生標準答案（oracle）。

用法：
  python scripts/make_oracle.py --repo <LiDAR-in-Adverse-Weather-Evaluation 路徑> \
      --frames data/wads/*.bin --out oracle/
輸出：oracle/<frame>_<filter>.label（uint8，依去重複後的原始順序，1=保留 0=刪除）
"""
import argparse, glob, os, sys
from functools import partial
import numpy as np

def load_dedup(path):
    scan = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    # 去重複點，但保留第一次出現的順序（與 C++ load_bin 一致）
    _, first = np.unique(scan, axis=0, return_index=True)
    return scan[np.sort(first)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--out", default="oracle")
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(args.repo, "Pointcloud_Filtering"))
    from pointcloud_filters import ROR_fn, SOR_fn, DROR_fn, DSOR_fn
    # 參數照 filter_analysis.py
    fns = {
        "ror":  partial(ROR_fn, radius=0.25, min_neighbour=3),
        "sor":  partial(SOR_fn, num_neighbour=3, std_mul=0.01, distance_upper_bound=np.inf),
        "dror": partial(DROR_fn, radius_multiplier=3, azimuth_angle_deg=0.4, min_neighbour=3,
                        min_search_radius=0, max_search_radius=10),
        "dsor": partial(DSOR_fn, num_neighbour=3, std_mul=0.01, range_mul=0.05,
                        distance_upper_bound=np.inf),
    }
    os.makedirs(args.out, exist_ok=True)
    frames = [f for pat in args.frames for f in glob.glob(pat)]
    for path in sorted(frames):
        cloud = load_dedup(path)
        stem = os.path.splitext(os.path.basename(path))[0]
        for name, fn in fns.items():
            mask = np.asarray(fn(cloud[:, :3]), dtype=np.uint8)
            mask.tofile(os.path.join(args.out, f"{stem}_{name}.label"))
        print(f"{stem}: {len(cloud)} points")

if __name__ == "__main__":
    main()
