#!/usr/bin/env bash
set -u

BIN=${BIN:-./build/denoise}
DATASET=${DATASET:-wads}

REPEATS=${REPEATS:-5}
SAMPLE=${SAMPLE:-0.02}

# Synthetic settings
SYNTHETIC_TYPE=${SYNTHETIC_TYPE:-mixed}
SYNTHETIC_SIZE=${SYNTHETIC_SIZE:-100000}

# Common benchmark settings
read -r -a FILTERS <<< "${FILTERS:-ror sor dror dsor}"
read -r -a CONFIGS <<< "${CONFIGS:-P1 P2 P3 P4 P5}"

if [ "$DATASET" = "wads" ]; then
    DATA_DIR=${DATA_DIR:-data/wads_sequence11/11_20211109T212945Z_001/11/velodyne}
    OUT_DIR=${OUT_DIR:-results/wads_round1}
    DEDUP=${DEDUP:-0}

    read -r -a FRAMES <<< "${FRAMES:-039498 039523 039548 039573 039599}"
    read -r -a THREADS <<< "${THREADS:-1 2 4 6}"

elif [ "$DATASET" = "synthetic" ]; then
    OUT_DIR=${OUT_DIR:-results/synthetic_stage_timing/${SYNTHETIC_TYPE}_${SYNTHETIC_SIZE}}

    # Match the WADS experiment's thread settings.
    read -r -a THREADS <<< "${THREADS:-1 2 4 6 8}"

    case "$SYNTHETIC_TYPE" in
        mixed)
            DISTRIBUTION="default"
            ;;
        clustered)
            DISTRIBUTION="clustered"
            ;;
        *)
            echo "ERROR: Unknown SYNTHETIC_TYPE: $SYNTHETIC_TYPE"
            exit 1
            ;;
    esac

    if ! [[ "$SYNTHETIC_SIZE" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: SYNTHETIC_SIZE must be a positive integer."
        exit 1
    fi

else
    echo "ERROR: DATASET must be 'wads' or 'synthetic'."
    exit 1
fi

mkdir -p "$OUT_DIR"

RAW="$OUT_DIR/raw.csv"
ERRORS="$OUT_DIR/errors.log"

echo "frame,filter,config,threads,repeat,n,regions,t_build,t_plan,t_phase1,t_global_stats_ms,t_phase2,lambda,sched_overhead,kept,mismatch,knn_thread_ms_sum,knn_thread_ms_max,compute_thread_ms_sum,compute_thread_ms_max,t_partition_ms,t_permutation_ms,t_chunks_ms,t_estimate_ms,t_assignment_ms" > "$RAW"
: > "$ERRORS"

if [ "$DATASET" = "wads" ]; then
    total=$((${#FRAMES[@]} * ${#FILTERS[@]} * ${#CONFIGS[@]} * ${#THREADS[@]} * REPEATS))
else
    total=$((${#FILTERS[@]} * ${#CONFIGS[@]} * ${#THREADS[@]} * REPEATS))
fi

current=0

if [ "$DATASET" = "wads" ]; then
    RUN_IDS=("${FRAMES[@]}")
else
    RUN_IDS=("${SYNTHETIC_TYPE}_${SYNTHETIC_SIZE}")
fi

for run_id in "${RUN_IDS[@]}"; do

    if [ "$DATASET" = "wads" ]; then
        input="$DATA_DIR/$run_id.bin"
    fi

    for filter in "${FILTERS[@]}"; do
        for config in "${CONFIGS[@]}"; do
            for threads in "${THREADS[@]}"; do
                for ((rep=1; rep<=REPEATS; rep++)); do
                    current=$((current + 1))

                    echo "[$current/$total] dataset=$run_id filter=$filter config=$config threads=$threads repeat=$rep"

                    tmp=$(mktemp)

                    args=(
                        --filter "$filter"
                        --config "$config"
                        --threads "$threads"
                        --build par
                        --sample "$SAMPLE"
                        --header
                        --profile
                    )

                    if [ "$DATASET" = "wads" ]; then
                        args+=(--input "$input")

                        if [ "$DEDUP" != "1" ]; then
                            args+=(--no-deduplicate)
                        fi
                    else
                        args+=(
                            --synthetic "$SYNTHETIC_SIZE"
                            --distribution "$DISTRIBUTION"
                        )
                    fi

                    if "$BIN" "${args[@]}" > "$tmp" 2>>"$OUT_DIR/stderr.log"; then

                        if [ "$(wc -l < "$tmp")" -ge 2 ]; then
                            tail -n 1 "$tmp" | awk -F, \
                                -v frame="$run_id" \
                                -v rep="$rep" \
                                'BEGIN { OFS="," } {
                                    printf "%s,%s,%s,%s,%s", frame,$1,$2,$3,rep
                                    for (i=4; i<=NF; i++) printf ",%s", $i
                                    printf "\n"
                                }' >> "$RAW"
                        else
                            echo "INVALID OUTPUT: $run_id $filter $config T=$threads rep=$rep" >> "$ERRORS"
                        fi
                    else
                        echo "FAILED: $run_id $filter $config T=$threads rep=$rep" >> "$ERRORS"
                    fi

                    rm -f "$tmp"
                done
            done
        done
    done
done

echo
echo "Finished: $RAW"
echo "Errors: $ERRORS"
echo "Successful rows: $(($(wc -l < "$RAW") - 1)) / $total"
