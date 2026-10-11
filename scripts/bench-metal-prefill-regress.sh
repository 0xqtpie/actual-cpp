#!/usr/bin/env bash
#
# bench-metal-prefill-regress.sh — detect Metal prefill regressions between two
# llama-bench builds via an interleaved A/B session.
#
# Usage:
#   scripts/bench-metal-prefill-regress.sh OLD_LLAMA_BENCH NEW_LLAMA_BENCH [MODEL] [REPS]
#
#   OLD_LLAMA_BENCH / NEW_LLAMA_BENCH: paths to two llama-bench binaries
#   MODEL: GGUF model (default: $LLAMA_BENCH_MODEL, must be set otherwise)
#   REPS: interleaved pairs to run (default: 5)
#
# What it does: runs llama-bench back-to-back, alternating OLD/NEW/NEW/OLD...,
# REPS times, each with the standard Metal prefill/decode harness flags
# (-p 512,2048 -n 128 -fa on -ctk f16 -ctv f16 -ngl 99). It then compares the
# per-rep paired medians for pp2048 and pp512 and FAILS (exit 1) if NEW is more
# than 2% slower than OLD at the median for either metric. Per-rep pairing
# cancels slow machine-state drift (thermals, other daemons) that invalidates
# absolute medians on Apple Silicon.
#
# Requires: jq or python3 for the JSON comparison.
#
set -euo pipefail

OLD="${1:?usage: $0 OLD_LLAMA_BENCH NEW_LLAMA_BENCH [MODEL] [REPS]}"
NEW="${2:?usage: $0 OLD_LLAMA_BENCH NEW_LLAMA_BENCH [MODEL] [REPS]}"
MODEL="${3:-${LLAMA_BENCH_MODEL:-}}"
REPS="${4:-5}"

[[ -x "$OLD" ]] || { echo "error: OLD binary not executable: $OLD" >&2; exit 2; }
[[ -x "$NEW" ]] || { echo "error: NEW binary not executable: $NEW" >&2; exit 2; }
[[ -n "$MODEL" && -f "$MODEL" ]] || { echo "error: model not found (pass as arg 3 or set LLAMA_BENCH_MODEL)" >&2; exit 2; }

TMP="$(mktemp -d /tmp/bench-metal-prefill-regress.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

run_one() { # side binary
    local side="$1" binary="$2"
    "$binary" -m "$MODEL" -p 512,2048 -n 128 -b 512 -ub 512 -t 8 \
        -ngl 99 -fa on -ctk f16 -ctv f16 -lm none -r 3 -o json \
        > "$TMP/$side-main.json" 2> "$TMP/$side-main.log"
}

echo "running $REPS interleaved pairs (OLD=$OLD NEW=$NEW)"
for rep in $(seq 1 "$REPS"); do
    if (( rep % 2 == 1 )); then
        run_one OLD "$OLD"; run_one NEW "$NEW"
    else
        run_one NEW "$NEW"; run_one OLD "$OLD"
    fi

    python3 - "$TMP" "$rep" <<'PYEOF'
import json, sys
tmp, rep = sys.argv[1], sys.argv[2]
for side in ('OLD', 'NEW'):
    rows = {(r['n_prompt']): r['avg_ts'] for r in json.load(open(f'{tmp}/{side}-main.json')) if r['n_prompt'] > 0}
    with open(f'{tmp}/pp512-{side}.txt', 'a') as f512, open(f'{tmp}/pp2048-{side}.txt', 'a') as f2048:
        f512.write(f"{rows[512]}\n")
        f2048.write(f"{rows[2048]}\n")
print(f"  rep {rep} done", file=sys.stderr)
PYEOF
done

echo ""
status=0
for metric in pp512 pp2048; do
    result=$(python3 - "$TMP" "$metric" "$REPS" <<'PYEOF'
import statistics as st, sys
tmp, metric, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
old = [float(x) for x in open(f'{tmp}/{metric}-OLD.txt')]
new = [float(x) for x in open(f'{tmp}/{metric}-NEW.txt')]
pairs = min(len(old), len(new))
deltas = sorted((n - o) / o * 100 for o, n in zip(old, new))
med = st.median(deltas)
print(f"{metric}: n={pairs} paired delta median {med:+.2f}% (min {deltas[0]:+.2f}% max {deltas[-1]:+.2f}%)"
      f" | OLD med {st.median(old):.1f} t/s NEW med {st.median(new):.1f} t/s")
sys.exit(1 if med < -2.0 else 0)
PYEOF
) || status=1
    echo "$result"
done

if (( status == 0 )); then
    echo "PASS: no prefill regression > 2% at the median"
else
    echo "FAIL: prefill regression detected (median drop > 2%)" >&2
fi
exit $status
