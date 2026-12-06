#!/usr/bin/env bash
# Person 3：OpenMP（CPU 暴力法 kNN）vs CUDA（GPU 暴力法 kNN）
#   ./scripts/bench_gpu.sh                         # 合成資料，多種點數
#   INPUT=frame.bin ./scripts/bench_gpu.sh         # 真實資料
# 每個設定 warm-up 1 次 + REPS 次取中位數（t_phase1 + t_phase2）。
# 注意：目前 CPU 端也是暴力法替身；P2 的 KD-tree 完成後 CPU 會變成 O(n log n)，要重新比較。
set -e
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}
export OMP_PLACES=${OMP_PLACES:-cores}
export OMP_DYNAMIC=false
BIN=${BIN:-./build/denoise}
FILTER=${FILTER:-sor}
SIZES=${SIZES:-"20000 50000 100000"}
CPU_CONFIG=${CPU_CONFIG:-P3}
CPU_THREADS=${CPU_THREADS:-"1 8 24"}
REPS=${REPS:-5}
OUT=${OUT:-bench_gpu.csv}

median() { sort -g | awk '{a[NR]=$1} END {print (NR%2) ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2}'; }
run() {   # $1 = 資料來源參數, $2 = config, $3 = threads → 印出中位數秒數與 kept
  local tmp; tmp=$(mktemp)
  $BIN $1 --filter $FILTER --config $2 --threads $3 > /dev/null          # warm-up
  for r in $(seq $REPS); do $BIN $1 --filter $FILTER --config $2 --threads $3; done |
    awk -F, '{print $8+$9, $12}' > "$tmp"
  echo "$(cut -d' ' -f1 "$tmp" | median) $(head -1 "$tmp" | cut -d' ' -f2)"
  rm -f "$tmp"
}

if [ -n "$INPUT" ]; then SRCS="--input:$INPUT"; else SRCS=$(for n in $SIZES; do echo "--synthetic:$n"; done); fi
echo "source,n,config,threads,time_s,kept,speedup_vs_T1" > "$OUT"
for s in $SRCS; do
  src=${s/:/ }
  n=$($BIN $src --filter $FILTER --config GPUf --threads 1 | cut -d, -f4)
  base=
  for c in "$CPU_CONFIG" GPU GPUf; do
    if [ "$c" = "$CPU_CONFIG" ]; then TS=$CPU_THREADS; else TS=$(echo $CPU_THREADS | awk '{print $NF}'); fi
    for t in $TS; do
      read -r sec kept < <(run "$src" $c $t)
      [ -z "$base" ] && base=$sec
      sp=$(awk -v b=$base -v s=$sec 'BEGIN {printf "%.1f", b/s}')
      echo "${s%%:*},$n,$c,$t,$sec,$kept,$sp" | tee -a "$OUT"
    done
  done
done
echo "-> $OUT" >&2
