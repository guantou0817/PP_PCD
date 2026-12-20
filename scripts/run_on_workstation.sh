#!/usr/bin/env bash
# 在課程工作站上跑完整實驗（Person 1）
#
# 工作站限制：run（Slurm, pp_qos）每個 job 最多 30 分鐘、同時只能 1 個 job。
# 計算節點是 12 vCPU 的虛擬機（實體 i5-10500 為 6 核 12 執行緒）；本組統一最多 8 個 thread。
# 若每次 denoise 都各自 `run`，排程開銷約 3 秒/次；所以這裡改成「每個 frame × filter 申請一次 CPUS 個 vCPU」，
# 在同一個 allocation 裡用 bench.py 跑完 seq + 所有 config × thread 數（每段約 2–4 分鐘）。
# T < CPUS 時只用到其中 T 個（OMP_PROC_BIND=close OMP_PLACES=cores），不會互相干擾。
#
#   FRAMES="~/data/wads/11/velodyne/039498.bin ..." OUT=results/round1.csv \
#     tmux new -d -s bench 'bash scripts/run_on_workstation.sh 2>&1 | tee results/round1.log'
#
# 可以中斷後重跑：bench.py 會跳過已完成的組合。
set -u
FRAMES=${FRAMES:?set FRAMES to a space-separated list of .bin files}
OUT=${OUT:-results/raw.csv}
FILTERS=${FILTERS:-"ror sor dror dsor"}
CPUS=${CPUS:-8}
THREADS=${THREADS:-"1 2 4 6 8"}
CONFIGS=${CONFIGS:-"seq P1 P2 P2g P3 P4 P5"}
REPEAT=${REPEAT:-10}
LABELS=${LABELS:-out/labels}
EXTRA=${EXTRA:-"--verify"}

source /etc/profile >/dev/null 2>&1 || true
module load pp 2>/dev/null || true
mkdir -p "$(dirname "$OUT")" "$LABELS"

for f in $FRAMES; do
  for flt in $FILTERS; do
    for attempt in 1 2 3 4 5; do
      echo "=== $(date +%T) $(basename "$f") $flt (attempt $attempt)"
      run -c "$CPUS" -- python3 scripts/bench.py --frames "$f" --filters $flt --configs $CONFIGS \
          --threads $THREADS --repeat "$REPEAT" --dump-labels "$LABELS" --out "$OUT" $EXTRA \
        && break
      echo "!!! failed, retry in $((attempt * 20))s"; sleep $((attempt * 20))
    done
  done
done
echo "=== ALL DONE $(date +%T)"
