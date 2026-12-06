#!/usr/bin/env bash
# Person 3：用大資料確認 busy time 與排程開銷合理
#   INPUT=frame.bin ./scripts/check_sched.sh          # 真實資料
#   N=200000 ./scripts/check_sched.sh                 # 合成資料（需 P2 的樹搜尋，否則暴力法很慢）
# 輸出：CSV 到 stdout；每個 thread 的明細到 $LOG
# 判讀：
#   - points_ok 必須是 yes（每點剛好處理一次）
#   - overhead/phase1：static(P1)、LPT(P4/P5) 應接近 0；dynamic,1(P2/P3) 應在幾 % 以內
#   - barrier 欄 = 做完後在等別人的時間，λ 越接近 1 越小
#   - T=1 時 busy ≈ phase1；T 加倍時 mean_busy 應大致不變（總工作量固定）
set -e
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}
export OMP_PLACES=${OMP_PLACES:-cores}
export OMP_DYNAMIC=false
BIN=${BIN:-./build/denoise}
FILTERS=${FILTERS:-"sor ror"}
CONFIGS=${CONFIGS:-"P1 P2 P2g P3 P4 P5"}
THREADS=${THREADS:-"1 2 4 8"}
LOG=${LOG:-sched_stats.log}
if [ -n "$INPUT" ]; then SRC="--input $INPUT"; else SRC="--synthetic ${N:-200000}"; fi

echo "OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES  src=$SRC" | tee "$LOG" >&2
first=1
for f in $FILTERS; do
  for c in $CONFIGS; do
    for t in $THREADS; do
      if [ $first = 1 ]; then H=--header; first=0; else H=; fi
      $BIN $SRC --filter $f --config $c --threads $t --stats $H 2>>"$LOG"
    done
  done
done
echo "--- 摘要（每次執行一行）---" >&2
grep -E "^# [a-z]+ P|phase1=" "$LOG" | paste - - >&2
