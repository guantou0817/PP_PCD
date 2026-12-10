"""產生類 LiDAR 合成掃描（含降雪雜訊與 WADS 格式 label），在拿到真實資料前測試用。

模擬 N_BEAMS 線旋轉式 LiDAR 打到：地面、幾個方塊（車/建築）、遠處圓柱牆；
再加入集中在感測器附近的「降雪點」（label 110，同 WADS 的 falling snow）與少量重複點。

  python scripts/gen_synthetic.py --out data/synth --scans 3 --beams 64 --cols 1800 --snow 0.08
產生 data/synth/velodyne/000000.bin 與 data/synth/labels/000000.label
"""
import argparse
import os

import numpy as np

SNOW, GROUND, CAR, BUILDING = 110, 40, 10, 50


def ray_cast(dirs, boxes, wall_r=60.0, ground_z=-1.8):
    n = len(dirs)
    t_best = np.full(n, np.inf)
    lab = np.zeros(n, np.uint32)
    # ground
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ground_z / dirs[:, 2]
    m = (t > 0) & (t < t_best)
    t_best[m], lab[m] = t[m], GROUND
    # cylinder wall x^2+y^2 = R^2
    rxy = np.hypot(dirs[:, 0], dirs[:, 1])
    t = wall_r / np.maximum(rxy, 1e-9)
    m = (t < t_best) & (ground_z <= t * dirs[:, 2]) & (t * dirs[:, 2] < 8)
    t_best[m], lab[m] = t[m], BUILDING
    # axis-aligned boxes (slab method)
    for lo, hi, cls in boxes:
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo[None, :] - 0) / dirs
            t2 = (hi[None, :] - 0) / dirs
        tmin = np.nanmax(np.minimum(t1, t2), axis=1)
        tmax = np.nanmin(np.maximum(t1, t2), axis=1)
        m = (tmax >= tmin) & (tmin > 0) & (tmin < t_best)
        t_best[m], lab[m] = tmin[m], cls
    return t_best, lab


def make_scan(rng, beams, cols, snow_frac, dup_frac):
    elev = np.deg2rad(np.linspace(-25, 3, beams))
    azim = np.linspace(-np.pi, np.pi, cols, endpoint=False)
    E, A = np.meshgrid(elev, azim, indexing="ij")
    E = E + rng.normal(0, 1e-4, E.shape)
    dirs = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)

    boxes = []
    for _ in range(rng.integers(6, 12)):
        c = rng.uniform(-40, 40, 2)
        if np.hypot(*c) < 6:
            continue
        size = rng.uniform([1.8, 1.8, 1.4], [5, 5, 6])
        lo = np.array([c[0] - size[0] / 2, c[1] - size[1] / 2, -1.8])
        boxes.append((lo, lo + size, CAR if size[2] < 2 else BUILDING))
    t, lab = ray_cast(dirs, boxes)
    ok = np.isfinite(t) & (t < 120)
    pts = dirs[ok] * (t[ok] + rng.normal(0, 0.01, ok.sum()))[:, None]
    lab = lab[ok]
    inten = rng.uniform(0, 1, len(pts))

    # 降雪：距離偏近，隨機方向（真正 WADS 的雪點也是孤立、稀疏的）
    n_snow = int(snow_frac * len(pts))
    r = np.clip(rng.exponential(6.0, n_snow) + 1.0, 1.0, 40)
    e = rng.uniform(np.deg2rad(-25), np.deg2rad(3), n_snow)
    a = rng.uniform(-np.pi, np.pi, n_snow)
    snow = np.stack([r * np.cos(e) * np.cos(a), r * np.cos(e) * np.sin(a), r * np.sin(e)], -1)
    pts = np.vstack([pts, snow])
    lab = np.concatenate([lab, np.full(n_snow, SNOW, np.uint32)])
    inten = np.concatenate([inten, rng.uniform(0, 0.2, n_snow)])

    cloud = np.column_stack([pts, inten]).astype(np.float32)
    # 重複點（測試去重）
    n_dup = int(dup_frac * len(cloud))
    di = rng.integers(0, len(cloud), n_dup)
    ins = rng.integers(0, len(cloud), n_dup)
    cloud = np.insert(cloud, ins, cloud[di], axis=0)
    lab = np.insert(lab, ins, lab[di])
    return cloud, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--scans", type=int, default=3)
    ap.add_argument("--beams", type=int, default=64)
    ap.add_argument("--cols", type=int, default=1800)
    ap.add_argument("--snow", type=float, default=0.08, help="雪點比例")
    ap.add_argument("--dup", type=float, default=0.002, help="重複點比例")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(os.path.join(a.out, "velodyne"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "labels"), exist_ok=True)
    for i in range(a.scans):
        cloud, lab = make_scan(rng, a.beams, a.cols, a.snow, a.dup)
        cloud.tofile(os.path.join(a.out, "velodyne", f"{i:06d}.bin"))
        lab.astype(np.uint32).tofile(os.path.join(a.out, "labels", f"{i:06d}.label"))
        print(f"scan {i}: {len(cloud)} points, snow={int((lab == SNOW).sum())}")


if __name__ == "__main__":
    main()
