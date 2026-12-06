#!/usr/bin/env bash
# Person 3：用 perf stat 量各設定的 cache miss（Linux 才有 perf）
#   INPUT=frame.bin ./scripts/perf_cache.sh
#   N=200000 THREADS=8 REPEAT=20 ./scripts/perf_cache.sh
#   CPUS=0-15 THREADS=8 ./scripts/perf_cache.sh        # 大小核機器：只用 P 核量
# 讀檔、建樹、建計畫每個設定都一樣；用 --repeat 讓濾波主導計數，設定之間的差異就是排程/存取順序造成的。
# 預期：P3–P5（KD-tree 順序）的 LLC / L1 miss 明顯少於 P1/P2（原始掃描順序）。
# 若出現 "not supported"，改用 EVENTS 指定機器有的事件（perf list 查）；
# 若權限不足：sudo sysctl kernel.perf_event_paranoid=1
set -e
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}
export OMP_PLACES=${OMP_PLACES:-cores}
export OMP_DYNAMIC=false
# 做完的 thread 去睡覺而不是空轉，否則 spin-wait 的 cycles/instructions 會算進來、灌水 IPC
export OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-passive}
# 大小核 CPU：perf 在未限制 CPU 時，cpu_atom 計數會出現沒有對應 task-clock 的假數字。
# 用 CPUS 把程式鎖在同一種核心上（i9-13900KF 的 P 核是 0-15），T <= 8 時建議 CPUS=0-15
CPUS=${CPUS:-}
PIN=; [ -n "$CPUS" ] && PIN="taskset -c $CPUS"
BIN=${BIN:-./build/denoise}
FILTER=${FILTER:-sor}
CONFIGS=${CONFIGS:-"P1 P2 P3 P4 P5"}
THREADS=${THREADS:-8}
REPEAT=${REPEAT:-20}
EVENTS=${EVENTS:-cycles,instructions,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses,LLC-loads,LLC-load-misses}
OUT=${OUT:-perf_cache.csv}
if [ -n "$INPUT" ]; then SRC="--input $INPUT"; else SRC="--synthetic ${N:-200000}"; fi
command -v perf >/dev/null || { echo "perf not found (sudo apt install linux-tools-\$(uname -r))" >&2; exit 1; }

echo "config,threads,event,count" > "$OUT"
for c in $CONFIGS; do
  tmp=$(mktemp)
  # -x, 產生 CSV：count,unit,event,...
  $PIN perf stat -x, -e "$EVENTS" -o "$tmp" -- \
    $BIN $SRC --filter $FILTER --config $c --threads $THREADS --repeat $REPEAT > /dev/null
  # 大小核 CPU（如 i9-13900KF）的事件會拆成 cpu_core/xxx/（P 核）與 cpu_atom/xxx/（E 核）兩行：
  #   event 欄 = 兩者相加；另外記一份 core.xxx（只有 P 核）。E 核不支援 L1 miss，miss 率只用 P 核算
  # "<not counted>" / "<not supported>" 不是數字，跳過
  grep -v '^#' "$tmp" | awk -F, -v c=$c -v t=$THREADS '
    NF>=3 && $1 ~ /^[0-9.]+$/ {
      e=$3; core = (e ~ /^cpu_core\//)
      sub(/^cpu_(core|atom)\//, "", e); sub(/\/.*$/, "", e)
      sum[e]+=$1; if (core) sum["core." e]+=$1
    }
    END { for (e in sum) printf "%s,%s,%s,%.0f\n", c, t, e, sum[e] }' >> "$OUT"
  rm -f "$tmp"
done

# 每個設定一行：miss 率
awk -F, 'NR>1 {v[$1","$3]=$4; cfg[$1]=1}
  END {
    printf "%-6s %14s %10s %10s %10s %14s\n", "config", "cycles", "IPC", "L1miss%", "LLCmiss%", "LLC-misses"
    for (c in cfg) {
      ipc = v[c",cycles"] > 0 ? v[c",instructions"]/v[c",cycles"] : 0
      p = (c",core.L1-dcache-loads" in v) ? "core." : ""    # 大小核：miss 率只用 P 核的計數
      l1  = v[c","p"L1-dcache-loads"] > 0 ? 100*v[c","p"L1-dcache-load-misses"]/v[c","p"L1-dcache-loads"] : 0
      llc = v[c","p"LLC-loads"] > 0 ? 100*v[c","p"LLC-load-misses"]/v[c","p"LLC-loads"] : 0
      printf "%-6s %14.0f %10.2f %10.2f %10.2f %14.0f\n", c, v[c",cycles"], ipc, l1, llc, v[c","p"LLC-load-misses"]
    }
  }' "$OUT" | sort
echo "raw counts -> $OUT" >&2
