#!/usr/bin/env bash
# Person 3：用 perf stat 量各設定的 cache miss（Linux 才有 perf）
#   INPUT=frame.bin ./scripts/perf_cache.sh
#   N=200000 THREADS=8 REPEAT=20 ./scripts/perf_cache.sh
# 讀檔、建樹、建計畫每個設定都一樣；用 --repeat 讓濾波主導計數，設定之間的差異就是排程/存取順序造成的。
# 預期：P3–P5（KD-tree 順序）的 LLC / L1 miss 明顯少於 P1/P2（原始掃描順序）。
# 若出現 "not supported"，改用 EVENTS 指定機器有的事件（perf list 查）；
# 若權限不足：sudo sysctl kernel.perf_event_paranoid=1
set -e
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}
export OMP_PLACES=${OMP_PLACES:-cores}
export OMP_DYNAMIC=false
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
  perf stat -x, -e "$EVENTS" -o "$tmp" -- \
    $BIN $SRC --filter $FILTER --config $c --threads $THREADS --repeat $REPEAT > /dev/null
  grep -v '^#' "$tmp" | awk -F, -v c=$c -v t=$THREADS 'NF>=3 && $1!="" {print c","t","$3","$1}' >> "$OUT"
  rm -f "$tmp"
done

# 每個設定一行：miss 率
awk -F, 'NR>1 {v[$1","$3]=$4; cfg[$1]=1}
  END {
    printf "%-6s %14s %10s %10s %10s\n", "config", "cycles", "IPC", "L1miss%", "LLCmiss%"
    for (c in cfg) {
      ipc = v[c",cycles"] > 0 ? v[c",instructions"]/v[c",cycles"] : 0
      l1  = v[c",L1-dcache-loads"] > 0 ? 100*v[c",L1-dcache-load-misses"]/v[c",L1-dcache-loads"] : 0
      llc = v[c",LLC-loads"] > 0 ? 100*v[c",LLC-load-misses"]/v[c",LLC-loads"] : 0
      printf "%-6s %14.0f %10.2f %10.2f %10.2f\n", c, v[c",cycles"], ipc, l1, llc
    }
  }' "$OUT" | sort
echo "raw counts -> $OUT" >&2
