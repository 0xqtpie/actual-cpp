#!/usr/bin/env bash
#
# fork-delta.sh
#
# Print how the committed tree (HEAD) differs from an upstream ref:
#   (a) fork-only files: present here, absent upstream
#   (b) differing files: present in both, content differs
# Files that exist only upstream are not listed; they are counted in the totals.
#
# Usage:
#   scripts/fork-delta.sh <upstream-ref>                # full listing, grouped by top-level directory
#   scripts/fork-delta.sh --summary <upstream-ref>      # per-directory totals only
#   scripts/fork-delta.sh --names-only <upstream-ref>   # "only<TAB>path" / "diff<TAB>path", sorted
#
# Line counts come from `git diff --numstat`: a fork-only file counts its lines,
# a differing file counts lines added and removed relative to upstream. Binary
# files count as zero lines and are marked "bin".

set -euo pipefail

mode=full
ref=
for arg in "$@"; do
    case "$arg" in
        --names-only) mode=names ;;
        --summary) mode=summary ;;
        -h|--help) sed -n '3,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "unknown option: $arg" >&2; exit 2 ;;
        *) if [[ -n "$ref" ]]; then echo "only one upstream ref is accepted" >&2; exit 2; fi; ref=$arg ;;
    esac
done
if [[ -z "$ref" ]]; then
    echo "usage: fork-delta.sh [--names-only|--summary] <upstream-ref>" >&2
    exit 2
fi

cd "$(git rev-parse --show-toplevel)"
git rev-parse -q --verify "$ref^{commit}" >/dev/null || { echo "not a commit: $ref" >&2; exit 2; }

numstat() {
    git -c core.quotepath=off diff --numstat --no-renames --diff-filter="$1" "$ref" HEAD
}

if [[ $mode == names ]]; then
    {
        numstat A | awk -F'\t' '{ print "only\t" $3 }'
        numstat M | awk -F'\t' '{ print "diff\t" $3 }'
    } | LC_ALL=C sort
    exit 0
fi

upstream_only=$(git diff --name-only --no-renames --diff-filter=D "$ref" HEAD | wc -l | tr -d ' ')

# Input: numstat rows (added, removed, path). kind is "only" or "diff".
report() {
    awk -F'\t' -v OFS='\t' '{ print (index($3, "/") ? substr($3, 1, index($3, "/")) : "(root)"), $1, $2, $3 }' |
        LC_ALL=C sort -t "$(printf '\t')" -k1,1 -k4 |
        awk -F'\t' -v kind="$1" -v mode="$mode" '
        function fmt(a, d) { return kind == "only" ? a " lines" : "+" a " -" d }
        function flush() {
            if (dir == "") return
            printf "  %-28s %5d files  %s\n", dir, nfiles, fmt(dadd, ddel)
            if (mode == "full") printf "%s", rows
        }
        {
            if ($1 != dir) { flush(); dir = $1; nfiles = 0; dadd = 0; ddel = 0; rows = "" }
            bin = ($2 == "-")
            a = bin ? 0 : $2; d = bin ? 0 : $3
            nfiles++; dadd += a; ddel += d; tfiles++; tadd += a; tdel += d
            if (mode == "full") rows = rows sprintf("    %14s  %s\n", bin ? "bin" : (kind == "only" ? a : "+" a " -" d), $4)
        }
        END {
            flush()
            printf "  %-28s %5d files  %s\n", "total", tfiles, fmt(tadd + 0, tdel + 0)
        }'
}

echo "fork delta: HEAD $(git rev-parse --short HEAD) vs $ref $(git rev-parse --short "$ref^{commit}")"
echo
echo "fork-only files (absent upstream)"
numstat A | report only
echo
echo "differing files (present in both)"
numstat M | report diff
echo
echo "upstream-only files (absent here, not listed): $upstream_only"
