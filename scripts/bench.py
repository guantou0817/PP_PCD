"""Person 1：benchmark 驅動程式（只用標準函式庫，工作站沒有 numpy 也能跑）。

對每個 frame × filter × config × threads 執行 ./build/denoise：1 次 warm-up + 10 次重複（proposal §4.4），
每次都是獨立的 process（每次都重新讀檔、建樹、規劃），原始結果逐行寫進 CSV，之後用 analyze.py 取中位數。

  # 課程工作站（本組統一最多 8 個 thread）：建議改用 scripts/run_on_workstation.sh，
  # 它每個 frame × filter 只申請一次資源；直接用 --launcher 則每次執行都要排程（約 3 秒/次）
  python3 scripts/bench.py --frames "data/wads/*.bin" --threads 1 2 4 6 8 \
      --launcher "run -c {T} --" --out results/raw.csv
  # 一般機器
  python3 scripts/bench.py --frames "data/*.bin" --threads 1 2 4 8 16 --out results/raw.csv

* config 預設 seq P1 P2 P2g P3 P4 P5；seq 只跑 T=1，是 speedup 的分母 τ_seq。
* 可以中斷後重跑：已完成（10 次都在）的組合會跳過。
* --dump-labels DIR：每個組合另外跑一次把 label 存成 DIR/<frame>_<filter>_<config>_T<T>.label，
  抓回有 numpy 的電腦用 verify.py 和標準答案逐點比對。
* --verify：叫 denoise 自己和 C++ 循序版比對（mismatch 欄位），不需要 numpy。
* 預設 OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=false（同 check_sched.sh）。
* 機器資訊寫到 <out>.env.txt（有 --launcher 時是在計算節點上抓的）。
"""
import argparse
import csv
import glob
import io
import os
import platform
import shlex
import subprocess
import sys
import time

CONFIGS = ["seq", "P1", "P2", "P2g", "P3", "P4", "P5"]
FILTERS = ["ror", "sor", "dror", "dsor"]
# denoise 輸出的欄位（和 src/main.cpp 的 --header 一致；t_*_ms 為毫秒，其餘 t_* 為秒）
CSV_COLS = ["filter", "config", "threads", "n", "regions", "t_build", "t_plan", "t_phase1", "t_global_stats_ms",
            "t_phase2", "lambda", "sched_overhead", "kept", "mismatch",
            "knn_thread_ms_sum", "knn_thread_ms_max", "compute_thread_ms_sum", "compute_thread_ms_max",
            "t_partition_ms", "t_permutation_ms", "t_chunks_ms", "t_estimate_ms", "t_assignment_ms"]
# 寫進 raw.csv 的欄位：維持舊版的 13 欄，舊結果可以直接續跑、analyze.py 不用改
KEEP_COLS = ["filter", "config", "threads", "n", "regions", "t_build", "t_plan", "t_phase1", "t_phase2",
             "lambda", "sched_overhead", "kept", "mismatch"]
OUT_COLS = ["frame", "rep"] + KEEP_COLS + ["threads_req", "wall", "load1", "host"]


TRANSIENT = ("sbatch: error", "srun: error", "Socket timed out", "Unable to contact slurm")


def run_denoise(cmd, env, retries=3):
    for attempt in range(retries + 1):
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        wall = time.time() - t0
        lines = [l for l in p.stdout.splitlines() if l and not l.startswith("filter,") and l.count(",") == len(CSV_COLS) - 1]
        # 排程系統（run/Slurm）暫時性錯誤：等一下再試，不算程式失敗
        if not lines and attempt < retries and any(t in p.stderr for t in TRANSIENT):
            print(f"   ! scheduler error, retry {attempt + 1}/{retries}: {p.stderr.strip().splitlines()[-1]}", flush=True)
            time.sleep(5 * (attempt + 1))
            continue
        break
    if p.returncode not in (0, 2) or not lines:   # 2 = --verify 發現 mismatch，仍記錄
        raise RuntimeError(f"denoise failed (exit {p.returncode}): {' '.join(cmd)}\n"
                           f"stdout: {p.stdout[-1500:]}\nstderr: {p.stderr[-1500:]}")
    row = next(csv.DictReader(io.StringIO(",".join(CSV_COLS) + "\n" + lines[-1])))
    if "WARNING: requested" in p.stderr:
        print("   ! " + p.stderr.strip().splitlines()[0], flush=True)
    return row, wall


def node_state():
    """執行當下的 1 分鐘平均負載與主機名（共用節點上用來判斷有沒有被別人干擾）。"""
    try:
        with open("/proc/loadavg") as fh:
            load1 = fh.read().split()[0]
    except OSError:
        load1 = ""
    return load1, platform.node()


def done_counts(path):
    cnt = {}
    if os.path.exists(path):
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                if int(r["rep"]) >= 0:
                    k = (r["frame"], r["filter"], r["config"], int(r["threads_req"]))
                    cnt[k] = cnt.get(k, 0) + 1
    return cnt


def write_env(path, launcher):
    pre = launcher.replace("{T}", "1") + " " if launcher else ""
    def sh(c):
        try:
            return subprocess.run(pre + c, shell=True, capture_output=True, text=True, timeout=120).stdout
        except Exception as e:  # noqa: BLE001
            return f"({e})\n"
    with open(path, "w") as fh:
        fh.write(f"date: {time.strftime('%Y-%m-%d %H:%M:%S')}\nargv: {' '.join(sys.argv)}\n\n")
        for title, c in [("lscpu", "lscpu"), ("memory", "free -h"), ("os", "uname -a"),
                         ("compiler", "g++ --version | head -1")]:
            fh.write(f"== {title} ==\n{sh(c)}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default="./build/denoise")
    ap.add_argument("--frames", nargs="+", required=True, help=".bin 檔或 glob（要加引號）")
    ap.add_argument("--filters", nargs="+", default=FILTERS, choices=FILTERS)
    ap.add_argument("--configs", nargs="+", default=CONFIGS)
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4, 6, 8])
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--launcher", default="", help='例如 "run -c {T} --"，{T} 換成 thread 數')
    ap.add_argument("--extra", default="", help="額外傳給 denoise 的參數，例如 \"--build seq\"")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--dump-labels", metavar="DIR")
    ap.add_argument("--dump-only", nargs="+", metavar="CONFIG[:T]",
                    help="只存這些組合的 label，例如 seq P5:8（大點雲時省空間）；預設全部都存")
    ap.add_argument("--no-bind", action="store_true")
    ap.add_argument("--out", default="results/raw.csv")
    a = ap.parse_args()

    frames = sorted(f for pat in a.frames for f in glob.glob(pat))
    if not frames:
        sys.exit("no frames matched")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    write_env(a.out + ".env.txt", a.launcher)
    env = dict(os.environ)
    if not a.no_bind:
        env.update(OMP_PROC_BIND="close", OMP_PLACES="cores", OMP_DYNAMIC="false")

    jobs = []
    for fr in frames:
        for f in a.filters:
            for c in a.configs:
                for t in ([1] if c == "seq" else a.threads):
                    jobs.append((fr, f, c, t))
    done = done_counts(a.out)
    todo = [j for j in jobs if done.get((os.path.basename(j[0]), j[1], j[2], j[3]), 0) < a.repeat]
    print(f"{len(frames)} frames, {len(jobs)} combos, {len(todo)} to run", flush=True)
    if a.dump_labels:
        os.makedirs(a.dump_labels, exist_ok=True)

    new_file = not os.path.exists(a.out)
    t_start = time.time()
    with open(a.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=OUT_COLS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for i, (fr, f, c, t) in enumerate(todo, 1):
            name = os.path.basename(fr)
            pre = shlex.split(a.launcher.replace("{T}", str(t))) if a.launcher else []
            base = pre + [a.bin, "--input", fr, "--filter", f, "--config", c, "--threads", str(t)] + shlex.split(a.extra)
            if a.verify:
                base.append("--verify")
            env["OMP_NUM_THREADS"] = str(t)
            want_dump = a.dump_labels and (not a.dump_only or c in a.dump_only or f"{c}:{t}" in a.dump_only)
            if want_dump:
                stem = os.path.splitext(name)[0]
                run_denoise(base + ["--out", os.path.join(a.dump_labels, f"{stem}_{f}_{c}_T{t}.label")], env)
            times = []
            for rep in range(-a.warmup, a.repeat):
                row, wall = run_denoise(base, env)
                load1, host = node_state()
                row.update(frame=name, rep=max(rep, -1), threads_req=t, wall=f"{wall:.4f}", load1=load1, host=host)
                w.writerow(row)
                if rep >= 0:
                    times.append(sum(float(row[k]) for k in ("t_build", "t_plan", "t_phase1", "t_phase2")))
            fh.flush()
            times.sort()
            el = time.time() - t_start
            print(f"[{i}/{len(todo)}] {name} {f} {c} T={t}: median total {times[len(times) // 2] * 1e3:.2f} ms"
                  f"{'  mismatch=' + row['mismatch'] if a.verify else ''}  (ETA {el / i * (len(todo) - i):.0f}s)",
                  flush=True)


if __name__ == "__main__":
    main()
