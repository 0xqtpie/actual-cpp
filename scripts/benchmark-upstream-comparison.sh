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

mac_charge() {
    pmset -g batt > "$1"
    if ! grep -q 'AC Power' "$1"; then
        echo 'Mac benchmark requires AC power' >&2
        return 1
    fi
    local charge
    charge=$(sed -nE 's/.*[[:space:]]([0-9]+)%;.*/\1/p' "$1")
    if [[ ! "$charge" =~ ^[0-9]+$ ]]; then
        echo 'Cannot determine Mac battery charge' >&2
        return 1
    fi
    printf '%s\n' "$charge"
}

check_mac_charge() {
    local current_charge
    current_charge=$(mac_charge "$1")
    if (( current_charge < initial_charge )); then
        echo 'Mac battery lost charge under AC load; rejecting this run' >&2
        return 1
    fi
}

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
            initial_charge=$(mac_charge "$output/$round-$engine-power.txt")
        fi
        date -u '+%Y-%m-%dT%H:%M:%SZ' > "$output/$round-$engine-start.txt"
        "$binary" -m "$model" -p 512,2048 -n 128 -b 512 -ub 512 -t 8 \
            -ngl 99 -fa on -ctk f16 -ctv f16 -lm none -r 3 -o json \
            > "$output/$round-$engine.json" 2> "$output/$round-$engine.log"
        if [[ $(uname) == Darwin ]]; then
            check_mac_charge "$output/$round-$engine-power-after-main.txt"
        fi
        "$binary" -m "$model" -p 0 -n 128 -d 4096 -b 512 -ub 512 -t 8 \
            -ngl 99 -fa on -ctk f16 -ctv f16 -lm none -r 3 -o json \
            > "$output/$round-$engine-context.json" 2> "$output/$round-$engine-context.log"
        if [[ $(uname) == Darwin ]]; then
            check_mac_charge "$output/$round-$engine-power-after-context.txt"
        fi
        date -u '+%Y-%m-%dT%H:%M:%SZ' > "$output/$round-$engine-end.txt"
    done
done
