"""P3：循序與各設定在 T=8 的分階段時間（建樹 / 規劃 / 濾波實際工作 / 不平衡損失）→ PNG。

數字來自 README「各階段時間」表（工作站，4 濾波平均）：
  12 萬點 = results/round1_t8_wads11、185 萬點 = results/scal_wads11。
  phase1 實際工作 = phase1 / λ，不平衡損失 = phase1 − 實際工作。
  總時間含 phase 2（判斷），太小畫不出來。

  python3 scripts/plot_stage_breakdown.py --out results/report/fig_stage_breakdown.png
  python3 scripts/plot_stage_breakdown.py --no-header ...   # 只要圖（簡報已有標題）
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONFIGS = ["Sequential", "P1 static", "P2 dynamic", "P3 KD + dynamic", "P4 LPT, W = N",
           "P5 LPT, W = N·V"]
P3_ROW = 3
# (build, planning, filtering work, imbalance loss) in ms
DATA = {
    "116k": {
        "title": "One WADS scan, 116k points",
        "totals": [114.67, 31.71, 26.31, 24.04, 28.39, 29.39],
        "rows": [(15.80, 0, 98.87, 0),
                 (8.19, 0.08, 18.19, 5.19), (8.15, 0.07, 17.62, 0.43), (8.15, 0.03, 15.42, 0.40),
                 (8.16, 0.05, 16.35, 3.78), (8.08, 1.94, 15.67, 3.66)],
        "fmt": "{:.1f}",
    },
    "1851k": {
        "title": "16 merged scans, 1.85M points",
        "totals": [2974, 829, 954, 599, 670, 689],
        "rows": [(472, 0, 2502, 0),
                 (264, 1, 474, 90), (263, 1, 677, 12), (262, 1, 324, 12),
                 (262, 1, 323, 83), (261, 26, 331, 70)],
        "fmt": "{:,.0f}",
    },
}
SEGMENTS = ["KD-tree build", "Planning", "Filtering: real work", "Filtering: waiting (imbalance)"]
# build = neutral context; the other three = reference palette slots 3, 1, 2
# (the first three slots validate on all pairs, so any adjacency is safe)
COLORS = ["#A3AAB6", "#00B894", "#257DE0", "#F47230"]
INK_ON = ["#191919", "#191919", "#FFFFFF", "#191919"]   # text inside each fill
SURFACE = "#FFFFFF"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#E6E6E6"


def panel(ax, d):
    rows, totals = d["rows"], d["totals"]
    seg_labels = []   # (left, width, text): dropped later if the text does not fit
    xmax = max(totals) * 1.09
    for y, r in enumerate(rows):
        left = 0.0
        for k, v in enumerate(r):
            if v <= 0:
                continue
            ax.barh(y, v, left=left, height=0.64, color=COLORS[k], edgecolor=SURFACE, linewidth=2)
            # build share on the sequential and P3 rows: the "build becomes the bottleneck" story
            if k == 0 and y in (0, P3_ROW):
                ax.text(left + v / 2, y, f"{r[0] / totals[y]:.0%}", ha="center", va="center",
                        fontsize=11, color=INK_ON[0], fontweight="bold")
            # planning and imbalance values, only where the text fits
            elif k in (1, 3):
                seg_labels.append((left, v, ax.text(left + v / 2, y, d["fmt"].format(v), ha="center", va="center",
                        fontsize=10, color=INK_ON[k], fontweight="bold")))
            left += v
        ax.text(left + xmax * 0.008, y, d["fmt"].format(totals[y]) + " ms", va="center",
                fontsize=12, color=TEXT, fontweight="bold" if y == P3_ROW else "normal")
    ax.axhline(0.5, color=GRID, linewidth=1.5)     # sequential above, parallel below
    ax.set_xlim(0, xmax)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(CONFIGS, fontsize=12, color=TEXT)
    ax.get_yticklabels()[P3_ROW].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=TEXT2, labelsize=10, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(d["title"] + "  (ms)", loc="left", fontsize=13, color=TEXT, pad=8)
    return seg_labels


def drop_labels_that_do_not_fit(fig, ax, seg_labels, pad_px=14):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    for left, v, t in seg_labels:
        seg_px = to_px((left + v, 0))[0] - to_px((left, 0))[0]
        if t.get_window_extent(r).width + pad_px > seg_px:
            t.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fig_stage_breakdown.png")
    ap.add_argument("--no-header", action="store_true", help="omit title and subtitle")
    ap.add_argument("--size", nargs=2, type=float, default=[13, 9.6], metavar=("W", "H"),
                    help="figure size in inches; smaller = larger text relative to the image")
    args = ap.parse_args()

    plt.rcParams["font.family"] = "DejaVu Sans"
    top = 0.87 if args.no_header else 0.80
    fig, axes = plt.subplots(2, 1, figsize=tuple(args.size), dpi=200, facecolor=SURFACE)
    fig.subplots_adjust(left=0.21, right=0.95, top=top, bottom=0.05, hspace=0.32)
    for ax, key in zip(axes, ["116k", "1851k"]):
        ax.set_facecolor(SURFACE)
        drop_labels_that_do_not_fit(fig, ax, panel(ax, DATA[key]))

    legend_y = 0.985
    if not args.no_header:
        fig.text(0.02, 0.965, "Where the time goes at T = 8", fontsize=18, color=TEXT,
                 fontweight="bold")
        fig.text(0.02, 0.93, "Course workstation, mean of 4 filters. Filtering is split into real "
                 "work and waiting for the slowest thread; totals include the tiny phase 2.",
                 fontsize=11, color=TEXT2)
        fig.text(0.02, 0.905, "Percent in the gray bar = KD-tree build share of total time. "
                 "Each panel has its own scale.", fontsize=11, color=TEXT2)
        legend_y = 0.89
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
    fig.legend(handles, SEGMENTS, loc="upper left", bbox_to_anchor=(0.015, legend_y), ncol=4,
               frameon=False, fontsize=11.5, handlelength=1.2, handleheight=1.0,
               columnspacing=2.0, labelcolor=TEXT)
    fig.savefig(args.out, facecolor=SURFACE)
    print("saved", args.out)


if __name__ == "__main__":
    main()
