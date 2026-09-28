# Laya multilingual reference validation

Native encoder and decision-head support is adapted from llama.cpp PR #29363,
commit ffc55c93bc33c1935983c0177375669bf0d7de35. The application adapter uses the
existing aci_batcher Chat Completions and Responses interfaces, including their
shared streaming serializers. No relay route or public API is added.

The qualified checkpoint is `convaiinnovations/laya-multilingual` revision
`e4e9ddf21a7b1903b7acffd8814ad4307bf63a67`. The converter accepts mmBERT-base
checkpoints with per-type calibration; option-specific calibration is rejected
rather than silently discarded. English ModernBERT-large and ggmlc GGUFs are
not supported by this runtime.

## Reproduce

```sh
uv venv --python 3.13 .laya-venv
uv pip install --python .laya-venv/bin/python -r tests/laya/requirements.txt
.laya-venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("convaiinnovations/laya-multilingual", revision="e4e9ddf21a7b1903b7acffd8814ad4307bf63a67", local_dir=".laya-model")'
.laya-venv/bin/python convert_hf_to_gguf.py .laya-model --outfile .laya-model/laya-f16.gguf --outtype f16
cmake -S . -B build-laya -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_APP=OFF
cmake --build build-laya --target llama-laya-cli test-aci-laya -j 4
LAYA_MODEL_DIR="$PWD/.laya-model" .laya-venv/bin/python tests/laya/gen_fixtures.py
.laya-venv/bin/python tests/laya/check_parity.py build-laya/bin/llama-laya-cli .laya-model/laya-f16.gguf
.laya-venv/bin/python tests/laya/check_parity.py build-laya/bin/llama-laya-cli .laya-model/laya-f16.gguf --device gpu
build-laya/bin/test-aci-laya .laya-model/laya-f16.gguf tests/laya/golden/mixed_unicode.json
```

Use F16. The initial Q8_0 experiment (F16 embeddings and scorer/action weights)
exceeded the 0.1 scorer-logit tolerance and is not qualified. CUDA has not been
qualified by these Mac checks. `--device gpu` chooses an available ggml GPU,
falling back to CPU if none is available; inspect backend logs when qualifying.

## Contract

Supply exactly one user message containing JSON with `state` and `questions`.
Responses also accepts that JSON as a string `input`. Each question uses `type`
(`choice`, `score`, or `noul`), `instructions`, and optional `criteria` (required
for choice and score). Results are JSON assistant text containing `answers`.
There is no generated-token loop; completion/output token usage is zero.

Requests allow 1-4 questions, 2-20 options, and at most 64 KiB of payload.
The checkpoint uses 1,024 tokens per question, with a 256-token question/option
budget. Option descriptions use the reference's truncation rules. States that
do not fit the remaining context are rejected. Tools, arbitrary output JSON
schemas, non-text input, multiple messages, RPC, MTP and DSpark are unsupported.
Sampling settings do not affect the deterministic decision distribution.

`confidence` follows upstream's type-specific semantics; `answer_confidence`
is the largest option probability on all types. Both are returned. Neither is
a guarantee of correctness on a new domain. The model can make confidently
incorrect decisions, particularly on negation. Fine-tuning and domain evaluation
are separate from proving runtime parity.

## Regression gates

Fixtures are regenerated with the pinned Python packages and checkpoint.
They cover English, Chinese, mixed French/Arabic/Chinese/emoji, structured state,
and three question types in one batch. The parity check requires exact tokens,
markers, options, legends and choice labels. Scorer logits have absolute tolerance
0.04; probabilities, confidence fields, scores and action probabilities have
absolute tolerance 0.01. Action logits near magnitude 1,500 use absolute tolerance
0.04 plus relative tolerance 0.002 for F16 accumulation. It exits nonzero on drift.

The batcher test exercises ordinary responses, both streaming serializers,
concurrent calls, malformed requests and cancellation through the production FFI.
