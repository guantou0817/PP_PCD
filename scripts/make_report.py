"""Person 1：產生報告 Evaluation 章節用的表格與圖。

輸入是 analyze.py / analyze_scaling.py 已經產生的結果資料夾：

  python scripts/make_report.py --round results/round1_t8_wads11 --scal results/scal_wads11 --out results/report

輸出（--out）
  tables.md                 所有表格（Markdown，可直接貼進報告或轉成 LaTeX）
  table_*.csv               同樣的表格，CSV 版
  fig_eval_accuracy.png     各濾波器的 precision / recall（WADS 雪花標記）
  fig_eval_threads.png      (a) speedup、(b) 不平衡比 λ 對 thread 數（四種濾波器平均）
  fig_eval_breakdown.png    T=最大 thread 數時各設定的時間組成（建樹 / 規劃 / 濾波）
  fig_eval_scaling.png      (a) 序列時間、(b) speedup 對點雲大小
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import CONFIG_LABEL, CONFIG_ORDER, FILTER_ORDER, IDEAL, PALETTE, TEXT, _cfg_style, _style  # noqa: E402

FILTER_LABEL = {"ror": "ROR", "sor": "SOR", "dror": "DROR", "dsor": "DSOR"}


def gmean(x):
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.log(x).mean()))


def md(df, floatfmt="{:.2f}"):
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r.values]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def legend_top(fig, ax, ncol=7):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=min(ncol, len(l)), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.04))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", required=True, help="第一輪結果資料夾（summary.csv、consistency.csv、raw.csv）")
    ap.add_argument("--scal", help="scalability 結果資料夾（scaling.csv）")
    ap.add_argument("--out", default="results/report")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = pd.read_csv(os.path.join(a.round, "summary.csv"))
    cons = pd.read_csv(os.path.join(a.round, "consistency.csv"))
    raw = pd.read_csv(os.path.join(a.round, "raw.csv"))
    par = s[s["config"] != "seq"]
    cfgs = [c for c in CONFIG_ORDER if c in set(par["config"])]
    threads = sorted(par["threads"].unique())
    tmax = max(threads)
    tables = []

    # --- Table 1：正確性與去噪品質 ---
    seqraw = raw[(raw["config"] == "seq") & (raw["rep"] >= 0)]
    t1 = []
    for f in FILTER_ORDER:
        c = cons[cons["filter"] == f]
        sr = seqraw[seqraw["filter"] == f]
        t1.append({"Filter": FILTER_LABEL[f],
                   "Label files": len(c), "Mismatches": int(c["mismatch"].sum()),
                   "Kept (%)": 100 * (sr["kept"] / sr["n"]).mean(),
                   "Precision": c.groupby("frame")["precision"].first().mean(),
                   "Recall": c.groupby("frame")["recall"].first().mean(),
                   "Seq. time (ms)": 1e3 * s[(s["config"] == "seq") & (s["filter"] == f)]["t_total"].mean()})
    t1 = pd.DataFrame(t1)
    tables.append(("table_accuracy", "Table A. Correctness and denoising quality (WADS seq. 11, 5 scans; "
                   "precision/recall on snow label 110; mismatches vs. the Python reference)", t1))

    # --- Table 2：speedup 對 thread 數（四種濾波器幾何平均） ---
    t2 = par.groupby(["config", "threads"])["speedup"].apply(gmean).unstack()
    t2 = t2.loc[cfgs].reset_index()
    t2["config"] = t2["config"].map(CONFIG_LABEL)
    t2.columns = ["Config"] + [f"T={t}" for t in threads]
    tables.append(("table_speedup", "Table B. End-to-end speedup over the sequential baseline "
                   "(geometric mean over 4 filters × 5 scans)", t2))

    # --- Table 3：T=max 時每個濾波器的 speedup ---
    t3 = par[par["threads"] == tmax].pivot_table(index="config", columns="filter", values="speedup")
    t3 = t3.loc[cfgs, FILTER_ORDER].reset_index()
    t3["config"] = t3["config"].map(CONFIG_LABEL)
    t3.columns = ["Config"] + [FILTER_LABEL[f] for f in FILTER_ORDER]
    tables.append(("table_speedup_filter", f"Table C. Speedup per filter at T={tmax}", t3))

    # --- Table 4：λ 對 thread 數 ---
    t4 = par.groupby(["config", "threads"])["lambda"].mean().unstack().loc[cfgs].reset_index()
    t4["config"] = t4["config"].map(CONFIG_LABEL)
    t4.columns = ["Config"] + [f"T={t}" for t in threads]
    tables.append(("table_lambda", "Table D. Load-imbalance ratio λ = max busy / mean busy (mean over filters)", t4))

    # --- Table 5：T=max 時的時間組成 ---
    b = par[par["threads"] == tmax].groupby("config")[["t_build", "t_plan", "t_phase1", "t_phase2", "t_total",
                                                        "preproc_share"]].mean().loc[cfgs]
    seqm = s[s["config"] == "seq"][["t_build", "t_phase1", "t_total"]].mean()
    t5 = pd.DataFrame({"Config": ["sequential"] + [CONFIG_LABEL[c] for c in cfgs],
                       "KD build (ms)": [1e3 * seqm["t_build"]] + list(1e3 * b["t_build"]),
                       "Planning (ms)": [0.0] + list(1e3 * b["t_plan"]),
                       "Filtering (ms)": [1e3 * seqm["t_phase1"]] + list(1e3 * (b["t_phase1"] + b["t_phase2"])),
                       "Total (ms)": [1e3 * seqm["t_total"]] + list(1e3 * b["t_total"]),
                       "Build share (%)": [100 * seqm["t_build"] / seqm["t_total"]]
                       + list(100 * b["t_build"] / b["t_total"])})
    tables.append(("table_breakdown", f"Table E. Time breakdown at T={tmax} (mean over filters and scans)", t5))

    # --- 圖：正確性 ---
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    x = np.arange(len(t1))
    ax.bar(x - 0.18, t1["Precision"], 0.34, color=PALETTE[0], label="precision")
    ax.bar(x + 0.18, t1["Recall"], 0.34, color=PALETTE[1], label="recall")
    for i, (p, r) in enumerate(zip(t1["Precision"], t1["Recall"])):
        ax.text(i - 0.18, p + 0.02, f"{p:.2f}", ha="center", fontsize=7, color=TEXT)
        ax.text(i + 0.18, r + 0.02, f"{r:.2f}", ha="center", fontsize=7, color=TEXT)
    ax.set_xticks(x, t1["Filter"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score on snow points", fontsize=9, color=TEXT)
    _style(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_eval_accuracy.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- 圖：speedup 與 λ 對 thread 數 ---
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    sp = par.groupby(["config", "threads"])["speedup"].apply(gmean).unstack()
    lam = par.groupby(["config", "threads"])["lambda"].mean().unstack()
    axes[0].plot(threads, threads, ls="--", color=IDEAL, lw=1, label="ideal")
    axes[1].axhline(1.0, ls="--", color=IDEAL, lw=1)
    for c in cfgs:
        col, mk = _cfg_style(c)
        kw = dict(color=col, marker=mk, ms=5, lw=2, markeredgecolor="white", markeredgewidth=1, label=CONFIG_LABEL[c])
        axes[0].plot(threads, sp.loc[c, threads], **kw)
        axes[1].plot(threads, lam.loc[c, threads], **kw)
    axes[0].set_ylabel("speedup $S_T$", fontsize=9, color=TEXT)
    axes[1].set_ylabel("imbalance ratio λ", fontsize=9, color=TEXT)
    for ax, t in zip(axes, ["(a) speedup", "(b) load imbalance"]):
        ax.set_xticks(threads)
        ax.set_xlabel("threads T", fontsize=9, color=TEXT)
        ax.set_title(t, fontsize=10, color=TEXT)
        _style(ax)
    legend_top(fig, axes[0])
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(a.out, "fig_eval_threads.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- 圖：時間組成 ---
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    names = ["seq"] + cfgs
    build = t5["KD build (ms)"].values
    plan = t5["Planning (ms)"].values
    filt = t5["Filtering (ms)"].values
    y = np.arange(len(names))[::-1]
    ax.barh(y, build, color=PALETTE[0], label="KD-tree build")
    ax.barh(y, plan, left=build, color=PALETTE[3], label="planning")
    ax.barh(y, filt, left=build + plan, color=PALETTE[2], label="filtering")
    ax.set_yticks(y, ["sequential"] + [f"{c} (T={tmax})" for c in cfgs], fontsize=8)
    ax.set_xlabel("median time (ms), mean over filters", fontsize=9, color=TEXT)
    _style(ax)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_eval_breakdown.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- scalability ---
    if a.scal:
        g = pd.read_csv(os.path.join(a.scal, "scaling.csv"))
        gp = g[g["config"] != "seq"]
        ns = sorted(g["n"].unique())
        t6 = gp.groupby(["config", "n"])["speedup"].apply(gmean).unstack().loc[cfgs]
        seqt = g[g["config"] == "seq"].groupby("n")["t_total"].mean() * 1e3
        t6 = t6.reset_index()
        t6["config"] = t6["config"].map(CONFIG_LABEL)
        t6.columns = ["Config"] + [f"{int(n / 1000)}k" for n in ns]
        seqrow = pd.DataFrame([["sequential time (ms)"] + list(seqt.loc[ns].values)], columns=t6.columns)
        tables.append(("table_scaling", "Table F. Scalability: speedup at the largest thread count vs. cloud size "
                       "(merged consecutive scans; geometric mean over filters). First row: sequential time.",
                       pd.concat([seqrow, t6], ignore_index=True)))
        lam6 = gp.groupby(["config", "n"])["lam"].mean().unstack().loc[cfgs].reset_index()
        lam6["config"] = lam6["config"].map(CONFIG_LABEL)
        lam6.columns = ["Config"] + [f"{int(n / 1000)}k" for n in ns]
        tables.append(("table_scaling_lambda", "Table G. λ vs. cloud size (mean over filters)", lam6))

        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
        sp = gp.groupby(["config", "n"])["speedup"].apply(gmean).unstack()
        axes[0].plot(ns, seqt.loc[ns], color=IDEAL, ls="--", marker="o", ms=4, lw=1.5, label="sequential")
        tt = gp.groupby(["config", "n"])["t_total"].mean().unstack() * 1e3
        for c in cfgs:
            col, mk = _cfg_style(c)
            kw = dict(color=col, marker=mk, ms=5, lw=2, markeredgecolor="white", markeredgewidth=1,
                      label=CONFIG_LABEL[c])
            axes[0].plot(ns, tt.loc[c, ns], **kw)
            axes[1].plot(ns, sp.loc[c, ns], **kw)
        axes[0].set_yscale("log")
        axes[0].set_ylabel("median total time (ms)", fontsize=9, color=TEXT)
        axes[1].set_ylabel(f"speedup $S_T$ (T={int(gp['threads'].max())})", fontsize=9, color=TEXT)
        for ax, t in zip(axes, ["(a) run time", "(b) speedup"]):
            ax.set_xscale("log")
            ax.set_xlabel("points (after de-dup)", fontsize=9, color=TEXT)
            ax.set_title(t, fontsize=10, color=TEXT)
            _style(ax)
        legend_top(fig, axes[0])
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(os.path.join(a.out, "fig_eval_scaling.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    with open(os.path.join(a.out, "tables.md"), "w", encoding="utf-8") as fh:
        for name, title, df in tables:
            df.to_csv(os.path.join(a.out, name + ".csv"), index=False)
            fmt = "{:.3f}" if "lambda" in name or name == "table_accuracy" else "{:.2f}"
            fh.write(f"### {title}\n\n{md(df, fmt)}\n\n")
    print(open(os.path.join(a.out, "tables.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
