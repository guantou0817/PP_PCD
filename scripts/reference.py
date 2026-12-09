"""Person 1：Python 標準答案（不需要另外 clone 參考 repo）。

四種濾波的公式、參數與數值型別逐行對齊參考程式
hgupta01/LiDAR-in-Adverse-Weather-Evaluation 的 Pointcloud_Filtering/pointcloud_filters.py
與 filter_analysis.py（WADS 參數）。和 make_oracle.py 產生的檔案格式、檔名相同。

  # 產生 oracle：oracle/<frame>_<filter>.label（uint8，1 = 保留）
  python scripts/reference.py --frames "data/wads/*.bin" --out oracle/
  # 順便確認和參考 repo 的原始函式逐點相同（需要先 clone 參考 repo）
  python scripts/reference.py --frames "data/wads/*.bin" --out oracle/ --check-repo ../LiDAR-in-Adverse-Weather-Evaluation

注意（C++ 要對齊的地方）：
  * k 含自己：查 k+1 個鄰居，dist[:,0] 是自己
  * DROR 的 range 是 2D、DSOR 是 3D，都是 np.linalg.norm(float32) → float32 精度
  * SOR/DSOR 變異數用 n-1，所有比較都是嚴格小於
"""
import argparse
import glob
import os
import sys

import numpy as np
import scipy.spatial

PARAMS = {
    "ror": dict(radius=0.25, min_neighbour=3),
    "sor": dict(num_neighbour=3, std_mul=0.01),
    "dror": dict(radius_multiplier=3, azimuth_angle_deg=0.4, min_neighbour=3,
                 min_search_radius=0, max_search_radius=10),
    "dsor": dict(num_neighbour=3, std_mul=0.01, range_mul=0.05),
}
FILTERS = list(PARAMS)


def load_bin(path, dedup=True):
    """回傳 (cloud[N,4] float32, raw_index[N])。去重複但保留原始掃描順序（同 C++ load_bin）。"""
    scan = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    if not dedup:
        return scan, np.arange(len(scan))
    _, first = np.unique(scan, axis=0, return_index=True)
    first = np.sort(first)
    return scan[first], first


def _knn(cloud, k, workers=-1):
    tree = scipy.spatial.KDTree(cloud[:, :3])
    d, _ = tree.query(cloud[:, :3], k=k, workers=workers)
    return d


def ror(cloud, radius, min_neighbour):
    kth = _knn(cloud, min_neighbour + 1)[:, min_neighbour]
    return kth < radius, dict(value=kth, bound=np.full(len(kth), float(radius)))


def dror(cloud, radius_multiplier, azimuth_angle_deg, min_neighbour, min_search_radius, max_search_radius):
    range_i = np.linalg.norm(cloud[:, :2], axis=1)                     # float32
    sr = radius_multiplier * range_i * (azimuth_angle_deg * np.pi / 180)  # 仍是 float32
    if min_search_radius > 0:
        sr[sr < min_search_radius] = min_search_radius
    if max_search_radius < 100:
        sr[sr > max_search_radius] = max_search_radius
    kth = _knn(cloud, min_neighbour + 1)[:, min_neighbour]
    return kth < sr, dict(value=kth, bound=sr.astype(np.float64))


def _mean_and_threshold(cloud, num_neighbour, std_mul):
    d = _knn(cloud, num_neighbour + 1)
    m = d[:, 1:].sum(axis=1) / num_neighbour
    n = len(m); s = m.sum(); sq = (m * m).sum()
    thr = s / n + std_mul * np.sqrt((sq - s * s / n) / (n - 1))
    return m, thr


def sor(cloud, num_neighbour, std_mul):
    m, thr = _mean_and_threshold(cloud, num_neighbour, std_mul)
    return m < thr, dict(value=m, bound=np.full(len(m), thr), threshold=thr)


def dsor(cloud, num_neighbour, std_mul, range_mul):
    m, thr = _mean_and_threshold(cloud, num_neighbour, std_mul)
    dyn = thr * range_mul * np.linalg.norm(cloud[:, :3], axis=1)
    return m < dyn, dict(value=m, bound=dyn, threshold=thr)


FUNCS = {"ror": ror, "sor": sor, "dror": dror, "dsor": dsor}


def run(cloud, name):
    """回傳 (keep bool[N], info)。info['value'] 與 info['bound'] 是判斷用的量，用來算 margin。"""
    return FUNCS[name](cloud, **PARAMS[name])


def paper_functions(repo):
    """從參考 repo 載入原始函式（參數照 filter_analysis.py）。"""
    from functools import partial
    sys.path.insert(0, os.path.join(repo, "Pointcloud_Filtering"))
    from pointcloud_filters import DROR_fn, DSOR_fn, ROR_fn, SOR_fn
    return {
        "ror": partial(ROR_fn, radius=0.25, min_neighbour=3),
        "sor": partial(SOR_fn, num_neighbour=3, std_mul=0.01, distance_upper_bound=np.inf),
        "dror": partial(DROR_fn, radius_multiplier=3, azimuth_angle_deg=0.4, min_neighbour=3,
                        min_search_radius=0, max_search_radius=10),
        "dsor": partial(DSOR_fn, num_neighbour=3, std_mul=0.01, range_mul=0.05, distance_upper_bound=np.inf),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", nargs="+", required=True, help=".bin 檔或 glob")
    ap.add_argument("--filters", nargs="+", default=FILTERS, choices=FILTERS)
    ap.add_argument("--out", default="oracle")
    ap.add_argument("--check-repo", help="參考 repo 路徑：逐點確認與原始函式相同")
    a = ap.parse_args()
    paper = paper_functions(a.check_repo) if a.check_repo else None
    os.makedirs(a.out, exist_ok=True)
    frames = sorted(f for pat in a.frames for f in glob.glob(pat))
    ok = True
    for path in frames:
        cloud, _ = load_bin(path)
        stem = os.path.splitext(os.path.basename(path))[0]
        msg = []
        for name in a.filters:
            keep, info = run(cloud, name)
            keep.astype(np.uint8).tofile(os.path.join(a.out, f"{stem}_{name}.label"))
            s = f"{name} kept={int(keep.sum())}"
            if paper is not None:
                diff = int((np.asarray(paper[name](cloud[:, :3])) != keep).sum())
                ok &= diff == 0
                s += f" vs_paper_diff={diff}"
            msg.append(s)
        print(f"{stem}: N={len(cloud)}  " + "  ".join(msg))
    if paper is not None:
        print("ALL MATCH PAPER" if ok else "MISMATCH WITH PAPER")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
