"""Person 1：把連續的 WADS scan 合併成較大的點雲，給 scalability 實驗用。

SemanticKITTI 格式：poses.txt 每行是第 i 個 scan 的 3×4 位姿（相機座標），calib.txt 的 Tr 是 LiDAR→相機。
LiDAR 在世界座標的位姿 = Tr⁻¹ · P_i · Tr；再相對於第一個 scan 的位姿表示，
所以合併後的座標系就是「第一個 scan 的 LiDAR 座標系」，感測器在原點。

  python scripts/merge_frames.py --seq-dir data/wads/11 --start 0 --counts 1 2 4 8 16 --out data/merged
  → data/merged/velodyne/s11_f0000_n16.bin（float32 ×4）與 data/merged/labels/s11_f0000_n16.label

注意：
  * 只用來量效能。DROR/DSOR 用「到感測器的距離」決定門檻，合併後其他 scan 的點離原點的距離
    已經不是它們被量到時的距離，所以合併點雲上的 precision/recall 沒有意義。
  * 每個 scan 內的重複點保留原樣，由 denoise 的 load_bin 去重（和單一 scan 的處理一致）。
"""
import argparse
import os

import numpy as np


def read_matrix_lines(path, key=None):
    rows = []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            if key is not None:
                k, _, rest = line.partition(":")
                if k.strip() != key:
                    continue
                line = rest
            vals = [float(v) for v in line.split()]
            m = np.eye(4)
            m[:3, :4] = np.array(vals).reshape(3, 4)
            rows.append(m)
    return rows


def lidar_poses(seq_dir):
    tr = read_matrix_lines(os.path.join(seq_dir, "calib.txt"), key="Tr")[0]
    tr_inv = np.linalg.inv(tr)
    return [tr_inv @ p @ tr for p in read_matrix_lines(os.path.join(seq_dir, "poses.txt"))]


def merge(seq_dir, start, count):
    scans = sorted(f for f in os.listdir(os.path.join(seq_dir, "velodyne")) if f.endswith(".bin"))
    if start + count > len(scans):
        raise SystemExit(f"only {len(scans)} scans, cannot take {count} from {start}")
    poses = lidar_poses(seq_dir)
    ref_inv = np.linalg.inv(poses[start])
    clouds, labels = [], []
    for i in range(start, start + count):
        stem = os.path.splitext(scans[i])[0]
        c = np.fromfile(os.path.join(seq_dir, "velodyne", scans[i]), dtype=np.float32).reshape(-1, 4)
        T = ref_inv @ poses[i]
        xyz = c[:, :3].astype(np.float64) @ T[:3, :3].T + T[:3, 3]
        out = c.copy()
        out[:, :3] = xyz.astype(np.float32)
        clouds.append(out)
        lf = os.path.join(seq_dir, "labels", stem + ".label")
        if os.path.exists(lf):
            labels.append(np.fromfile(lf, dtype=np.uint32))
    return np.concatenate(clouds), (np.concatenate(labels) if len(labels) == count else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq-dir", required=True, help="WADS sequence 資料夾（含 velodyne/ labels/ poses.txt calib.txt）")
    ap.add_argument("--start", type=int, default=0, help="從第幾個 scan 開始（依檔名排序）")
    ap.add_argument("--counts", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--out", default="data/merged")
    a = ap.parse_args()
    seq = os.path.basename(os.path.normpath(a.seq_dir))
    os.makedirs(os.path.join(a.out, "velodyne"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "labels"), exist_ok=True)
    for n in a.counts:
        cloud, lab = merge(a.seq_dir, a.start, n)
        stem = f"s{seq}_f{a.start:04d}_n{n:02d}"
        cloud.tofile(os.path.join(a.out, "velodyne", stem + ".bin"))
        if lab is not None:
            lab.tofile(os.path.join(a.out, "labels", stem + ".label"))
        n_unique = len(np.unique(cloud, axis=0))
        print(f"{stem}: {n} scans, {len(cloud)} points ({n_unique} after de-dup), {cloud.nbytes / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
