"""Person 1：把 bench.py 的原始 CSV 整理成報告用的表格與圖（proposal §4.4）。需要 pandas、matplotlib。

  python scripts/analyze.py results/raw.csv --outdir results/

輸出
  per_frame.csv   每個 (frame, filter, config, threads) 的中位數與 speedup
  summary.csv     跨 frame 彙整：speedup 取幾何平均，其他取中位數
  fig_speedup.png、fig_speedup_filter.png、fig_efficiency.png、fig_imbalance.png、fig_overhead.png、fig_breakdown.png

定義
  τ_T        = t_build + t_plan + t_phase1 + t_phase2（KD-tree 建構 + 分區/估計/分配 + 濾波兩階段）
  S_T        = τ_seq / τ_T，τ_seq 是同一個 frame、同一個 filter 的 --config seq 中位數
  S_T(filter)= 只看濾波時間 (t_phase1 + t_phase2) 的 speedup
  E_T        = S_T / T
  λ          = max_i τ_i / mean_i τ_i（denoise 的 lambda 欄位，每次 run 一個值，再取中位數）
  sched      = mean_i (loop_i − busy_i)（denoise 的 sched_overhead 欄位）
  preproc    = t_plan / τ_T
"""
import argparse
import os

import numpy as np
import pandas as pd

CONFIG_ORDER = ["P1", "P2", "P2g", "P3", "P4", "P5"]
CONFIG_LABEL = {"seq": "sequential", "P1": "P1 static", "P2": "P2 dynamic", "P2g": "P2 guided",
                "P3": "P3 KD order + dynamic", "P4": "P4 LPT, W=N_j", "P5": "P5 LPT, W=N_j·V_j"}
# 固定順序指派的類別色（不循環；某個 config 沒跑，其他 config 的顏色也不會變）
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
FILTER_ORDER = ["ror", "sor", "dror", "dsor"]
TEXT, GRID, AXIS, IDEAL = "#333333", "#e6e6e6", "#999999", "#8a8a8a"


def load(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df[df["rep"] >= 0].copy()
    if "threads_req" in df:
        df["threads"] = df["threads_req"]
    df["t_total"] = df["t_build"] + df["t_plan"] + df["t_phase1"] + df["t_phase2"]
    df["t_filter"] = df["t_phase1"] + df["t_phase2"]
    df["preproc_share"] = df["t_plan"] / df["t_total"]
    return df


def per_frame(df):
    keys = ["frame", "filter", "config", "threads"]
    cols = ["t_build", "t_plan", "t_phase1", "t_phase2", "t_total", "t_filter", "lambda",
            "sched_overhead", "preproc_share", "kept", "mismatch"]
    g = df.groupby(keys)[cols].median().reset_index()
    g["runs"] = df.groupby(keys).size().values
    seq = g[g["config"] == "seq"].set_index(["frame", "filter"])
    if seq.empty:
        print("WARNING: 沒有 --config seq 的資料，無法算 speedup")
    idx = list(zip(g["frame"], g["filter"]))
    g["speedup"] = [seq["t_total"].get(k, np.nan) for k in idx] / g["t_total"]
    g["speedup_filter"] = [seq["t_filter"].get(k, np.nan) for k in idx] / g["t_filter"]
    g["efficiency"] = g["speedup"] / g["threads"]
    return g


def summarize(g):
    def gmean(x):
        x = np.asarray(x, float); x = x[np.isfinite(x) & (x > 0)]
        return float(np.exp(np.log(x).mean())) if len(x) else np.nan
    keys = ["filter", "config", "threads"]
    s = g.groupby(keys).agg(
        speedup=("speedup", gmean), speedup_filter=("speedup_filter", gmean),
        t_total=("t_total", "median"), t_build=("t_build", "median"), t_plan=("t_plan", "median"),
        t_phase1=("t_phase1", "median"), t_phase2=("t_phase2", "median"),
        lambda_=("lambda", "median"), sched_overhead=("sched_overhead", "median"),
        preproc_share=("preproc_share", "median"), frames=("frame", "nunique")).reset_index()
    s = s.rename(columns={"lambda_": "lambda"})
    s["efficiency"] = s["speedup"] / s["threads"]
    return s


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
    ax.tick_params(colors=TEXT, labelsize=8)


def _cfg_style(c):
    i = CONFIG_ORDER.index(c) if c in CONFIG_ORDER else len(PALETTE) - 1
    return PALETTE[i], MARKERS[i]


def line_grid(s, metric, ylabel, fname, outdir, ideal=None, scale=1.0):
    import matplotlib.pyplot as plt
    filters = [f for f in FILTER_ORDER if f in set(s["filter"])]
    cfgs = [c for c in CONFIG_ORDER if c in set(s["config"])]
    fig, axes = plt.subplots(1, len(filters), figsize=(3.1 * len(filters), 3.0), sharey=True, squeeze=False)
    for ax, f in zip(axes[0], filters):
        d = s[s["filter"] == f]
        ts = sorted(d["threads"].unique())
        if ideal == "linear":
            ax.plot(ts, ts, ls="--", color=IDEAL, lw=1, label="ideal")
        elif ideal is not None:
            ax.axhline(ideal, ls="--", color=IDEAL, lw=1, label="ideal")
        for c in cfgs:
            dc = d[d["config"] == c].sort_values("threads")
            col, mk = _cfg_style(c)
            ax.plot(dc["threads"], dc[metric] * scale, color=col, marker=mk, ms=5, lw=2,
                    markeredgecolor="white", markeredgewidth=1, label=CONFIG_LABEL[c])
        ax.set_xscale("log", base=2); ax.set_xticks(ts); ax.set_xticklabels([str(t) for t in ts])
        ax.minorticks_off()
        ax.set_title(f.upper(), fontsize=10, color=TEXT)
        ax.set_xlabel("threads", fontsize=9, color=TEXT)
        _style(ax)
    axes[0][0].set_ylabel(ylabel, fontsize=9, color=TEXT)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=min(len(l), 7), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(os.path.join(outdir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)


def breakdown(s, outdir):
    """最大 thread 數下各設定的階段時間（堆疊長條，左邊是 seq）。"""
    import matplotlib.pyplot as plt
    tmax = int(s.loc[s["config"] != "seq", "threads"].max()) if (s["config"] != "seq").any() else 1
    filters = [f for f in FILTER_ORDER if f in set(s["filter"])]
    stages = [("t_build", "KD-tree build", "#257de0"), ("t_plan", "partition + estimate + assign", "#f47230"),
              ("t_phase1", "filter phase 1 (kNN)", "#00b894"), ("t_phase2", "filter phase 2", "#f2a600")]
    fig, axes = plt.subplots(1, len(filters), figsize=(3.1 * len(filters), 3.3), squeeze=False)
    for ax, f in zip(axes[0], filters):
        d = s[(s["filter"] == f) & ((s["threads"] == tmax) | (s["config"] == "seq"))].set_index("config")
        xs = [c for c in ["seq"] + CONFIG_ORDER if c in d.index]
        bottom = np.zeros(len(xs))
        for col, lab, colr in stages:
            v = np.array([d.loc[c, col] * 1e3 for c in xs])
            ax.bar(range(len(xs)), v, bottom=bottom, color=colr, width=0.7, label=lab, edgecolor="white", linewidth=1)
            bottom += v
        ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs, rotation=45, fontsize=8)
        ax.set_title(f"{f.upper()} (T={tmax})", fontsize=10, color=TEXT)
        _style(ax)
    axes[0][0].set_ylabel("median time (ms)", fontsize=9, color=TEXT)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(outdir, "fig_breakdown.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", nargs="+")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    df = load(a.raw)
    g = per_frame(df); s = summarize(g)
    g.to_csv(os.path.join(a.outdir, "per_frame.csv"), index=False)
    s.to_csv(os.path.join(a.outdir, "summary.csv"), index=False)
    if (df["mismatch"] > 0).any():
        print("WARNING: 有 run 的 mismatch > 0（平行結果與循序版不同）：")
        print(df[df["mismatch"] > 0][["frame", "filter", "config", "threads", "mismatch"]].drop_duplicates().to_string(index=False))

    tmax = s["threads"].max()
    cols = ["filter", "config", "threads", "t_total", "speedup", "speedup_filter", "efficiency",
            "lambda", "sched_overhead", "preproc_share", "frames"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(f"== T = {tmax}（以及 seq） ==")
        print(s[(s["threads"] == tmax) | (s["config"] == "seq")][cols].to_string(index=False))

    if not a.no_plots:
        import matplotlib
        matplotlib.use("Agg")
        par = s[s["config"] != "seq"]
        line_grid(par, "speedup", "speedup $S_T$ (end-to-end)", "fig_speedup.png", a.outdir, ideal="linear")
        line_grid(par, "speedup_filter", "speedup (filtering only)", "fig_speedup_filter.png", a.outdir, ideal="linear")
        line_grid(par, "efficiency", "parallel efficiency $E_T$", "fig_efficiency.png", a.outdir, ideal=1.0)
        line_grid(par, "lambda", "imbalance ratio λ", "fig_imbalance.png", a.outdir, ideal=1.0)
        line_grid(par, "sched_overhead", "scheduling overhead (ms)", "fig_overhead.png", a.outdir, scale=1e3)
        breakdown(s, a.outdir)
        print(f"figures → {a.outdir}/")


if __name__ == "__main__":
    main()
