#!/usr/bin/env bash
# 一致性測試：每種濾波 × 每種設定 × 不同 thread 數，平行結果都必須跟循序版完全一樣
set -e
BIN=${BIN:-./build/denoise}
N=${N:-8000}
first=1
fail=0
CONFIGS="P1 P2 P2g P3 P4 P5"
# 有 CUDA 且有 GPU 才測 GPU / GPUf
if $BIN --synthetic 100 --filter ror --config GPUf --threads 1 >/dev/null 2>&1; then
  CONFIGS="$CONFIGS GPU GPUf"
else
  echo "(skip GPU: no CUDA build or no device)" >&2
fi
for f in ror sor dror dsor; do
  for c in $CONFIGS; do
    for t in 1 2 4; do
      if [ $first = 1 ]; then H=--header; first=0; else H=; fi
      if ! $BIN --synthetic $N --filter $f --config $c --threads $t --verify $H; then
        echo "FAIL: $f $c t=$t" >&2; fail=1
      fi
    done
  done
done
[ $fail = 0 ] && echo "ALL PASS" >&2
exit $fail
