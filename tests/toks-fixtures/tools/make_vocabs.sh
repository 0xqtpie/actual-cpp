#!/usr/bin/env bash
#
# Rebuild the vocab GGUFs of generated toks challenges that are not in the tree, and check them against the pinned
# sha256s. Used by CI on a cache miss; works the same on a developer machine.
#
#   tests/toks-fixtures/tools/make_vocabs.sh <challenge dir>... <out dir>
#
# For each challenge, reads <challenge dir>/tools/specs.json (every Hugging Face revision pinned) and
# <challenge dir>/VOCAB_SHA256SUMS, downloads each tokenizer without credentials, converts it with
# convert_hf_to_gguf.py --vocab-only --no-tokenizer-json and leaves the vocabs in <out dir>. Fails, naming the vocab,
# if a download or conversion fails or a vocab is not byte for byte the pinned one. Then:
# cmake -DACI_TOKS_VOCAB_DIR=<out dir>.
#
# Two Python environments are created under <out dir>/.work: the converter's pinned requirements, and the same with
# FALLBACK_TRANSFORMERS for a repo whose tokenizer_config.json the pinned transformers cannot load (lfm2).

set -euo pipefail

FALLBACK_TRANSFORMERS="transformers==5.27.1 tokenizers==0.23.3"

if [ $# -lt 2 ]; then
    echo "usage: $0 <challenge dir>... <out dir>" >&2
    exit 2
fi
challenges=()
while [ $# -gt 1 ]; do
    challenges+=("$(cd "$1" && pwd)")
    shift
done
mkdir -p "$1"
out=$(cd "$1" && pwd)
tree=$(cd "$(dirname "$0")/../../.." && pwd)
work="$out/.work"
python=${PYTHON:-python3}

for env in conv conv-fallback; do
    if [ ! -x "$work/$env/bin/python" ]; then
        "$python" -m venv "$work/$env"
        "$work/$env/bin/python" -m pip install --quiet --disable-pip-version-check \
            -r "$tree/requirements/requirements-convert_hf_to_gguf.txt"
    fi
done
# shellcheck disable=SC2086
"$work/conv-fallback/bin/python" -m pip install --quiet --disable-pip-version-check $FALLBACK_TRANSFORMERS

: > "$out/SHA256SUMS.new"
for challenge in "${challenges[@]}"; do
    # each challenge converts in its own directory: two challenges can pin one pre-tokenizer name at two revisions
    cwork="$work/$(basename "$challenge")"
    "$work/conv/bin/python" "$tree/tests/toks-fixtures/tools/toks_family.py" vocabs \
        --specs "$challenge/tools/specs.json" --check "$challenge/VOCAB_SHA256SUMS" --work "$cwork" \
        --converter-python "$work/conv/bin/python" --converter-python "$work/conv-fallback/bin/python"

    while read -r digest name; do
        if [ -e "$out/$name" ] && ! cmp -s "$cwork/vocabs/$name" "$out/$name"; then
            echo "$name: $(basename "$challenge") pins other bytes than the file already in $out" >&2
            exit 1
        fi
        cp "$cwork/vocabs/$name" "$out/$name"
    done < "$challenge/VOCAB_SHA256SUMS"
    cat "$challenge/VOCAB_SHA256SUMS" >> "$out/SHA256SUMS.new"
done
sort -u "$out/SHA256SUMS.new" > "$out/SHA256SUMS"
rm "$out/SHA256SUMS.new"
(cd "$out" && if command -v sha256sum > /dev/null; then sha256sum -c --quiet SHA256SUMS; else shasum -a 256 -c --quiet SHA256SUMS; fi)
rm -rf "$work"
echo "$(wc -l < "$out/SHA256SUMS" | tr -d ' ') vocabs in $out"
