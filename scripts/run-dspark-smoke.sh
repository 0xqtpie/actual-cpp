#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: $0 BUILD_DIR MODEL_CACHE_DIR" >&2
    exit 2
fi

build_dir=$1
model_cache_dir=$2
target_name=Qwen_Qwen3-8B-bf16.gguf
draft_name=dspark_qwen3_8b_block7.q4_k_m.gguf
target_sha256=3eaf8da180bdfef9b16b22c4a9460872e8dcaaf315ee7e29413c9f8baa5fe6b8
draft_sha256=deb1d430786611029053df3ce578bf80e5cf64d831c1ad67b51f0bfe49df5c95
target_url='https://huggingface.co/bartowski/Qwen_Qwen3-8B-GGUF/resolve/0b69f75b7472688e6808490aa2b85efdb81b5ce7/Qwen_Qwen3-8B-bf16.gguf?download=true'
draft_url='https://huggingface.co/ankk98/dspark-qwen3-8b-block7-Q4_K_M-GGUF/resolve/6e846aaea504df5955f60f0ec4c70380c5289970/dspark_qwen3_8b_block7.q4_k_m.gguf?download=true'

mkdir -p "$model_cache_dir"

download_model() {
    local url=$1
    local sha256=$2
    local destination=$3
    local partial=${destination}.partial

    if [[ -f "$destination" ]] && echo "$sha256  $destination" | sha256sum --check --status; then
        echo "Using verified cached model: $destination"
        return
    fi

    if [[ -f "$destination" ]]; then
        mv "$destination" "${destination}.invalid.$(date +%s)"
    fi

    if [[ -f "$partial" ]] && echo "$sha256  $partial" | sha256sum --check --status; then
        mv "$partial" "$destination"
        return
    fi

    curl \
        --fail \
        --location \
        --retry 5 \
        --retry-all-errors \
        --continue-at - \
        --output "$partial" \
        "$url"

    echo "$sha256  $partial" | sha256sum --check --status
    mv "$partial" "$destination"
}

target_path=$model_cache_dir/$target_name
draft_path=$model_cache_dir/$draft_name

download_model "$target_url" "$target_sha256" "$target_path"
download_model "$draft_url" "$draft_sha256" "$draft_path"

"$build_dir/bin/test-aci-batcher-dspark" "$target_path" "$draft_path"
