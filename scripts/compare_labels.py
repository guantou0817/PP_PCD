"""逐點比對兩個 label 檔：python scripts/compare_labels.py ours.label oracle.label"""
import sys
import numpy as np
a = np.fromfile(sys.argv[1], dtype=np.uint8)
b = np.fromfile(sys.argv[2], dtype=np.uint8)
if len(a) != len(b):
    sys.exit(f"點數不同：{len(a)} vs {len(b)}（去重複或讀檔方式不一致）")
diff = np.flatnonzero(a != b)
print(f"一致率 {1 - len(diff) / len(a):.6f}，不一致 {len(diff)} / {len(a)} 點")
if len(diff):
    print("前幾個不一致的點編號：", diff[:10].tolist())
sys.exit(1 if len(diff) else 0)
