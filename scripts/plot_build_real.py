"""P3：真實 WADS 上建樹時間（循序 vs 平行建樹 T=8，工作站）→ PNG，簡報第 10 頁用。

數字來自 README「各階段時間」表：12 萬點 = results/round1_t8_wads11，185 萬點 = results/scal_wads11。

  python3 scripts/plot_build_real.py results/report/fig_build_real.png
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
plt.rcParams["font.family"] = "Noto Sans CJK JP"
SEQ, PAR, TRACK, INK = "#9AA3B5", "#3B6BAF", "#EBE8E1", "#1F2937"
rows = [("12 萬點", "循序", 15.8, 15.8, SEQ, "15.8"),
        ("", "平行建樹，T=8", 8.2, 15.8, PAR, "8.2 (1.9×)"),
        ("185 萬點", "循序", 472, 472, SEQ, "472"),
        ("", "平行建樹，T=8", 262, 472, PAR, "262 (1.8×)")]
fig, ax = plt.subplots(figsize=(6.4, 2.5), dpi=200)
ys = [3.6, 2.8, 1.2, 0.4]
for y, (grp, lab, v, ref, c, txt) in zip(ys, rows):
    ax.barh(y, 1.0, height=0.5, color=TRACK, zorder=1)
    ax.barh(y, v / ref, height=0.5, color=c, zorder=2)
    ax.text(-0.04, y, lab, ha="right", va="center", fontsize=11, color=INK)
    ax.text(1.04, y, txt, ha="left", va="center", fontsize=11, color=INK, fontweight="bold")
    if grp:
        ax.text(-0.62, y - 0.4, grp, ha="left", va="center", fontsize=11.5, color=INK, fontweight="bold")
ax.set_xlim(-0.62, 1.45); ax.set_ylim(-0.1, 4.4); ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)
fig.savefig(sys.argv[1], dpi=200, facecolor="white")
