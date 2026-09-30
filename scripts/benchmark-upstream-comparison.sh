#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 5 ]]; then
    echo 'Usage: benchmark-upstream-comparison.sh MODEL OUTPUT BASELINE_BENCH CANDIDATE_BENCH UPSTREAM_BENCH' >&2
    exit 2
fi
model=$1
output=$2
baseline=$3
candidate=$4
upstream=$5
[[ -f "$model" ]]
for binary in "$baseline" "$candidate" "$upstream"; do
    [[ -x "$binary" ]]
done
mkdir "$output"
printf '%s\n' "$model" "$baseline" "$candidate" "$upstream" > "$output/inputs.txt"
uname -a > "$output/host.txt"

for round in 1 2 3; do
    case "$round" in
        1) order='baseline candidate upstream' ;;
        2) order='candidate upstream baseline' ;;
        3) order='upstream baseline candidate' ;;
    esac
    for engine in $order; do
        case "$engine" in
            baseline) binary=$baseline ;;
            candidate) binary=$candidate ;;
            upstream) binary=$upstream ;;
        esac
        if [[ $(uname) == Darwin ]]; then
            pmset -g batt > "$output/$round-$engine-power.txt"
            if ! grep -q 'AC Power' "$output/$round-$engine-power.txt"; then
                echo 'Mac benchmark requires AC power' >&2
                exit 1
            fi
        fi
        date -u '+%Y-%m-%dT%H:%M:%SZ' > "$output/$round-$engine-start.txt"
        "$binary" -m "$model" -p 512,2048 -n 128 -b 512 -ub 512 -t 8 \
            -ngl 99 -fa on -ctk f16 -ctv f16 -lm none -r 3 -o json \
            > "$output/$round-$engine.json" 2> "$output/$round-$engine.log"
        "$binary" -m "$model" -p 0 -n 128 -d 4096 -b 512 -ub 512 -t 8 \
            -ngl 99 -fa on -ctk f16 -ctv f16 -lm none -r 3 -o json \
            > "$output/$round-$engine-context.json" 2> "$output/$round-$engine-context.log"
        date -u '+%Y-%m-%dT%H:%M:%SZ' > "$output/$round-$engine-end.txt"
    done
done
