#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "usage: $0 BUILD_DIR TARGET_GGUF DSPARK_GGUF" >&2
    exit 2
fi

build_dir=$1
target_path=$2
draft_path=$3

[[ -f "$target_path" ]] || { echo "target GGUF not found: $target_path" >&2; exit 2; }
[[ -f "$draft_path" ]] || { echo "DSpark GGUF not found: $draft_path" >&2; exit 2; }

"$build_dir/bin/test-actual-server-dspark" "$build_dir/bin/actual-server" "$target_path" "$draft_path"
