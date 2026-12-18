#!/usr/bin/env bash
#
# check-fork-manifest.sh
#
# Check FORK.md against the tree: every file that exists only here, differs from upstream, or is an upstream
# file absent here must belong to exactly one entry of FORK.md. Fails on a file no entry claims, on a pattern
# that matches nothing, and on a file claimed by two entries.
#
# Usage:
#   scripts/check-fork-manifest.sh                      # upstream base as recorded in FORK.md
#   scripts/check-fork-manifest.sh <upstream-ref>       # another base
#   scripts/check-fork-manifest.sh --upstream-tip REF   # also require the base to be the merge base with REF
#   scripts/check-fork-manifest.sh --list               # print each differing path with its entry
#
# How the base is found and verified is described at the top of scripts/check_fork_manifest.py.
# scripts/fork-delta.sh <upstream-ref> prints the same delta with line counts.

set -euo pipefail

exec python3 "$(dirname "$0")/check_fork_manifest.py" "$@"
