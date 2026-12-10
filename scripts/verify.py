"""Person 1：C++ 輸出的 label 與 Python 標準答案逐點比對，並算 WADS 雪點 precision / recall。

label 檔名規則：<frame>_<filter>[_任何後綴].label，例如 bench.py --dump-labels 產生的
000123_sor_P5_T6.label。同一個 frame/filter 的所有 label 檔都會被比對。

  python scripts/verify.py --frames "data/wads/*.bin" --labels-dir out/labels
  python scripts/verify.py --frames "data/wads/*.bin" --labels-dir out/labels --wads-labels --csv results/consistency.csv

不一致的點會列出 value / bound / 相對 margin。|margin| < 1e-9 標為 BOUNDARY：
代表浮點加總順序不同（例如平行 reduction）讓剛好落在門檻上的點翻轉，而不是邏輯錯誤。
（工作站沒有 numpy：在工作站跑 bench.py --dump-labels，把 label 抓回有 numpy 的電腦再跑這支。）
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference as R  # noqa: E402

EPS_BOUNDARY = 1e-9


def wads_label_path(bin_path):
    d, f = os.path.split(bin_path)
    parent, last = os.path.split(d)
    if last == "velodyne":
        d = os.path.join(parent, "labels")
    return os.path.join(d, os.path.splitext(f)[0] + ".label")


def snow_metrics(keep, sem, snow_ids):
    snow = np.isin(sem, snow_ids)
    pred = ~keep                       # 被濾掉 = 預測為雪
    tp = int((pred & snow).sum()); fp = int((pred & ~snow).sum()); fn = int((~pred & snow).sum())
    return (tp / (tp + fp) if tp + fp else float("nan"), tp / (tp + fn) if tp + fn else float("nan"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--filters", nargs="+", default=R.FILTERS, choices=R.FILTERS)
    ap.add_argument("--wads-labels", action="store_true", help="讀 ../labels/<frame>.label 算 precision/recall")
    ap.add_argument("--snow-ids", type=int, nargs="+", default=[110],
                    help="算作雪的 semantic id（WADS：110 falling snow、111 accumulated snow，請以資料集說明為準）")
    ap.add_argument("--csv")
    ap.add_argument("--show", type=int, default=5, help="每組最多列出幾個不一致的點")
    a = ap.parse_args()

    rows, n_fail, n_files = [], 0, 0
    for path in sorted(f for pat in a.frames for f in glob.glob(pat)):
        stem = os.path.splitext(os.path.basename(path))[0]
        cloud, raw_idx = R.load_bin(path)
        sem = None
        if a.wads_labels and os.path.exists(wads_label_path(path)):
            sem = (np.fromfile(wads_label_path(path), dtype=np.uint32) & 0xFFFF)[raw_idx]
        for f in a.filters:
            files = sorted(glob.glob(os.path.join(a.labels_dir, f"{stem}_{f}.label")) +
                           glob.glob(os.path.join(a.labels_dir, f"{stem}_{f}_*.label")))
            if not files:
                continue
            ref, info = R.run(cloud, f)
            pr_ref = snow_metrics(ref, sem, a.snow_ids) if sem is not None else None
            for lf in files:
                n_files += 1
                test = np.fromfile(lf, dtype=np.uint8).astype(bool)
                tag = os.path.basename(lf)
                if len(test) != len(ref):
                    print(f"[FAIL] {tag}: {len(test)} 點，標準答案 {len(ref)} 點（去重複規則不同？）")
                    n_fail += 1
                    continue
                bad = np.flatnonzero(test != ref)
                rel = np.abs(info["value"][bad] - info["bound"][bad]) / np.maximum(np.abs(info["bound"][bad]), 1e-300)
                n_bnd = int((rel < EPS_BOUNDARY).sum())
                status = "OK" if len(bad) == 0 else ("BOUNDARY" if n_bnd == len(bad) else "FAIL")
                n_fail += status == "FAIL"
                line = f"[{status}] {tag}: N={len(ref)} kept={int(test.sum())} mismatch={len(bad)} (boundary={n_bnd})"
                row = dict(frame=stem, filter=f, file=tag, n=len(ref), kept=int(test.sum()),
                           mismatch=len(bad), boundary=n_bnd, status=status)
                if sem is not None:
                    p, r = snow_metrics(test, sem, a.snow_ids)
                    line += f"  precision={p:.4f} recall={r:.4f} (ref {pr_ref[0]:.4f}/{pr_ref[1]:.4f})"
                    row.update(precision=p, recall=r)
                print(line)
                for i, m in list(zip(bad, rel))[:a.show]:
                    print(f"    idx={i} ref={bool(ref[i])} test={bool(test[i])} value={info['value'][i]:.17g} "
                          f"bound={info['bound'][i]:.17g} rel_margin={m:.2e}")
                rows.append(row)
    if a.csv and rows:
        os.makedirs(os.path.dirname(os.path.abspath(a.csv)), exist_ok=True)
        with open(a.csv, "w", newline="") as fh:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader(); w.writerows(rows)
    print(f"{n_files} label files checked, {n_fail} FAIL")
    sys.exit(1 if n_fail or n_files == 0 else 0)


if __name__ == "__main__":
    main()
