"""P3：本地 i9（8 個 P 核）speedup 與 λ 對 thread 數，樣式對齊簡報第 9 頁（工作站版）→ PNG。

資料：results/local_wads/per_frame.csv（每個 frame×filter×config×T 的中位數）。
預設只取序列 11 的 5 個 frame（和工作站那頁同一組 scan）；--all 用 15 個 frame。
speedup 對 4 濾波 × frames 取幾何平均，λ 取中位數（同 scripts/analyze.py）。

  python3 scripts/plot_local_speedup_lambda.py --out results/report/fig_local_speedup_lambda.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONFIGS = [("P1", "P1 static", "#3B7DD8"), ("P2", "P2 dynamic", "#EE7A3B"),
           ("P2g", "P2 guided", "#2FAE8A"), ("P3", "P3 KD order", "#F2A623"),
           ("P4", "P4 LPT (N)", "#E68AB2"), ("P5", "P5 LPT (N·V)", "#6A4CE2")]
TEXT, TEXT2, GRID = "#222222", "#666666", "#D9D9D9"


def seq_of(frame):
    n = int(str(frame).split(".")[0])
    return "s11" if n < 39700 else ("s15" if n < 40300 else "s30")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/local_wads/per_frame.csv")
    ap.add_argument("--all", action="store_true", help="use all 15 frames (seq 11, 15, 30)")
    ap.add_argument("--out", default="fig_local_speedup_lambda.png")
    a = ap.parse_args()

    d = pd.read_csv(a.csv)
    d = d[d.config != "seq"]
    if not a.all:
        d = d[d.frame.map(seq_of) == "s11"]
    print("frames:", d.frame.nunique())
    g = d.groupby(["config", "threads"]).agg(
        sp=("speedup", lambda x: float(np.exp(np.log(x).mean()))),
        lam=("lambda", "median")).reset_index()

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6), dpi=200)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.11, wspace=0.18)
    T = [1, 2, 4, 6, 8]
    ax1.plot([1, 8], [1, 8], ls="--", color="#AAAAAA", lw=1.5)
    for key, label, c in CONFIGS:
        s = g[g.config == key].sort_values("threads")
        lw, ms = (3.4, 8) if key == "P3" else (2, 6)
        z = 5 if key == "P3" else 3
        for ax, col in ((ax1, "sp"), (ax2, "lam")):
            ax.plot(s.threads, s[col], color=c, lw=lw, marker="o", ms=ms, mec="white", mew=1.2,
                    zorder=z, label=label)
    p3 = g[(g.config == "P3") & (g.threads == 8)].sp.item()
    ax1.annotate(f"{p3:.1f}×", (8, p3), xytext=(8, 10), textcoords="offset points",
                 ha="center", fontsize=12, fontweight="bold", color=TEXT)
    ax1.set_ylim(0, 8); ax1.set_ylabel("speedup $S_T$", color=TEXT2)
    ax2.set_ylim(1.0, 1.35); ax2.set_ylabel("imbalance λ = max / mean busy", color=TEXT2)
    for ax in (ax1, ax2):
        ax.set_xticks(T); ax.set_xlim(0.5, 8.5); ax.set_xlabel("threads T", color=TEXT2)
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT2, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#BBBBBB")
    h, l = ax1.get_legend_handles_labels()
    leg = fig.legend(h[:6], l[:6], loc="upper center", ncol=6, frameon=False, fontsize=11,
                     bbox_to_anchor=(0.5, 0.99), handlelength=1.8, columnspacing=2.4)
    leg.get_texts()[3].set_fontweight("bold")
    fig.savefig(a.out, facecolor="white")
    print("saved", a.out)
    print(g.pivot(index="config", columns="threads", values="sp").round(2))
    print(g.pivot(index="config", columns="threads", values="lam").round(3))


if __name__ == "__main__":
    main()
