"""Person 1：scalability 分析（點雲大小 → speedup、λ、前處理占比、時間）。

輸入是 bench.py 跑 merge_frames.py 產生的點雲（不同大小）得到的原始 CSV。

  python scripts/analyze_scaling.py results/scal.csv --outdir results/scal --threads 8

輸出
  scaling.csv              每個 (filter, config, n) 在指定 thread 數下的中位數與 speedup
  fig_scal_speedup.png     speedup vs 點數（每個 config 一條線）
  fig_scal_imbalance.png   λ vs 點數
  fig_scal_preproc.png     P4/P5 的前處理（t_plan）占總時間比例 vs 點數
  fig_scal_time.png        seq 與各 config 的總時間 vs 點數（log-log）
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import CONFIG_LABEL, CONFIG_ORDER, FILTER_ORDER, IDEAL, TEXT, _cfg_style, _style, load  # noqa: E402


def table(df, threads):
    keys = ["frame", "filter", "config", "threads"]
    g = df.groupby(keys).agg(n=("n", "median"), t_total=("t_total", "median"), t_filter=("t_filter", "median"),
                             t_build=("t_build", "median"), t_plan=("t_plan", "median"),
                             lam=("lambda", "median"), preproc=("preproc_share", "median")).reset_index()
    seq = g[g["config"] == "seq"].set_index(["frame", "filter"])
    idx = list(zip(g["frame"], g["filter"]))
    g["seq_total"] = [seq["t_total"].get(k, np.nan) for k in idx]
    g["speedup"] = g["seq_total"] / g["t_total"]
    g["speedup_filter"] = [seq["t_filter"].get(k, np.nan) for k in idx] / g["t_filter"]
    return g[(g["threads"] == threads) | (g["config"] == "seq")].sort_values(["filter", "config", "n"])


def plot(g, metric, ylabel, fname, outdir, configs=None, ideal=None, logy=False, scale=1.0, include_seq=False):
    import matplotlib.pyplot as plt
    filters = [f for f in FILTER_ORDER if f in set(g["filter"])]
    cfgs = configs or [c for c in CONFIG_ORDER if c in set(g["config"])]
    fig, axes = plt.subplots(1, len(filters), figsize=(3.1 * len(filters), 3.0), sharey=True, squeeze=False)
    for ax, f in zip(axes[0], filters):
        d = g[g["filter"] == f]
        if include_seq:
            s = d[d["config"] == "seq"].sort_values("n")
            ax.plot(s["n"], s[metric] * scale, color=IDEAL, ls="--", marker="o", ms=4, lw=1.5, label="sequential")
        if ideal is not None:
            ax.axhline(ideal, ls="--", color=IDEAL, lw=1, label="ideal")
        for c in cfgs:
            dc = d[d["config"] == c].sort_values("n")
            if dc.empty:
                continue
            col, mk = _cfg_style(c)
            ax.plot(dc["n"], dc[metric] * scale, color=col, marker=mk, ms=5, lw=2,
                    markeredgecolor="white", markeredgewidth=1, label=CONFIG_LABEL[c])
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_title(f.upper(), fontsize=10, color=TEXT)
        ax.set_xlabel("points (after de-dup)", fontsize=9, color=TEXT)
        _style(ax)
    axes[0][0].set_ylabel(ylabel, fontsize=9, color=TEXT)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=min(len(l), 7), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(os.path.join(outdir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", nargs="+")
    ap.add_argument("--outdir", default="results/scal")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    g = table(load(a.raw), a.threads)
    g.to_csv(os.path.join(a.outdir, "scaling.csv"), index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        par = g[g["config"] != "seq"]
        for m in ["speedup", "lam", "preproc"]:
            print(f"== {m} (T={a.threads}, mean over filters) ==")
            print(par.pivot_table(index="config", columns="n", values=m, aggfunc="mean").to_string())
        print("== sequential total (ms) ==")
        print((g[g["config"] == "seq"].pivot_table(index="filter", columns="n", values="t_total") * 1e3).to_string())

    import matplotlib
    matplotlib.use("Agg")
    par = g[g["config"] != "seq"]
    plot(par, "speedup", f"speedup $S_T$ at T={a.threads}", "fig_scal_speedup.png", a.outdir)
    plot(par, "lam", f"imbalance ratio λ at T={a.threads}", "fig_scal_imbalance.png", a.outdir, ideal=1.0)
    plot(par, "preproc", "t_plan / total", "fig_scal_preproc.png", a.outdir, configs=["P4", "P5"])
    plot(g, "t_total", "median total time (ms)", "fig_scal_time.png", a.outdir, logy=True, scale=1e3, include_seq=True)
    print(f"figures → {a.outdir}/")


if __name__ == "__main__":
    main()
