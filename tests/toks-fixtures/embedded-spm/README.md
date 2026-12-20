# toks challenge, embedded tokenizer.json, sentencepiece BPE vocabs

The challenge of `tests/toks-fixtures/embedded` for `LLAMA_VOCAB_TYPE_SPM` (`tokenizer.ggml.model = llama`): a frozen,
checksummed statement of what `llama_tokenize` must return for a sentencepiece BPE vocab whose GGUF carries its
model's `tokenizer.json`. Same harness (`../embedded/check.cmake`, `test-tokenizer-toks-embed`,
`test-tokenizer-toks`), same modes and rules R1 and R2, its own pinned root in `tests/CMakeLists.txt`.

## Provenance

- Reference: Hugging Face tokenizers 0.23.2 on each family's own `tokenizer.json`, unchanged, fetched without
  authentication at the revision in `MANIFEST.json`.
- Base vocabs: `models/ggml-vocab-phi-3.gguf` and `models/ggml-vocab-llama-spm.gguf` as they were;
  `models/ggml-vocab-mistral-7b.gguf` is new, written by `convert_hf_to_gguf.py --vocab-only --no-tokenizer-json` from
  `mistralai/Mistral-7B-v0.1` at the same revision.
- Corpus: the 180 texts of `../embedded` plus the 15 in `tools/make_embedded_spm_challenge.py`: leading, trailing and
  repeated spaces, a literal U+2581, byte-token spellings, control tokens inside and beside text with the spaces their
  added tokens strip, and the text of a converter filler token (`[PAD32011]`).

| family | pipeline in the file | base vocab | tokenizer.json |
|---|---|---|---|
| phi-3 | Prepend + Replace normalizer; added tokens that strip the space to their right | `ggml-vocab-phi-3.gguf` | `microsoft/Phi-3-mini-4k-instruct` |
| llama-spm | Prepend + Replace normalizer | `ggml-vocab-llama-spm.gguf` | `elyza/ELYZA-japanese-Llama-2-7b` (the Llama 2 vocab) |
| llama-spm-retyped | the same, `<unk>` (id 0) retyped USER_DEFINED | the same | the same |
| mistral-7b | Metaspace pre-tokenizer, `prepend_scheme: first` | `ggml-vocab-mistral-7b.gguf` | `mistralai/Mistral-7B-v0.1` |
| llama-2-file | Prepend + Replace, `<s>` `</s>` `<unk>` as *normalized* added tokens | `ggml-vocab-llama-spm.gguf` | `NousResearch/Llama-2-7b-hf` |

## Tests

`test-tokenizer-toks-embedded-spm-*`:

- `phi-3`, `llama-spm`, `mistral-7b` (and `-chunked`): the backend must be the embedded file and every id exact in
  the three modes; a planted corrupted expected id must be caught.
- `llama-spm-retyped`: `parse_special = false` follows the GGUF token types (R2 changes 14 texts).
- `mistral-7b-no-canary` is served (toks agrees with the native tokenizer on the probes); `phi-3-no-canary` is not.
- Negative controls, each of which must log the refusal and stay native: `phi-3-token-edited`, `phi-3-token-retyped`,
  `phi-3-wrong-file` (Mistral's file), `phi-3-canary-wrong`, `llama-2-file-loses-control-tokens`,
  `llama-spm-other-settings` (the GGUF says `add_space_prefix = false`, its file prepends one) and
  `llama-spm-byte-spelled-wrong`.
- `phi-3-aci-toks-0`, `phi-3-native-fails`: the native tokenizer misses this challenge on one text, the filler token,
  which it matches as a token and Hugging Face reads as text. On the other 194 texts, and on all 195 for `llama-spm`
  and `mistral-7b`, the native tokenizer and the embedded file return the same ids in all three modes: for these
  vocabs the route changes speed, not ids.

## The control-token rule

`llama-2-file` is why a sentencepiece vocab has one more load-time condition
(`toks_embedded_keeps_control_tokens`, `src/llama-vocab.cpp`). Llama 2's `tokenizer.json` lists `<s>` and `</s>` as
normalized added tokens; its normalizer prepends U+2581 and they then match only after a space. `a</s>a` is
`▁a </ s > a` from that file and `▁a </s> a` natively. llama.cpp renders a chat template to text and tokenizes it with
`parse_special`, so serving that file would turn a template's control tokens into pieces even though toks reproduces
the file, and its recorded ids, exactly. Each control token's text must therefore encode to that token alone, by
itself and between letters, or the file is not used.

## The plain-text rule

The native sentencepiece path follows the GGUF's own settings: `tokenizer.ggml.add_space_prefix` and the prepend
scheme the converter read. For every vocab measured here it returns the file's ids on text without special tokens
(above, and 0 of 155 special-free corpus texts differ for nine converted models). A GGUF whose settings contradict
its embedded file was converted with other options or carries another revision's file, and nothing says the file is
the one to believe, so a sentencepiece vocab is served from its file only if toks and the native path agree on the
six fixed probes, which contain no special token (`toks_embedded_keeps_plain_text`). What the route changes for this
vocab type is therefore confined to text with special, added or filler tokens in it, and speed.

## Which file may be embedded: what was measured

The loader can only prove that toks reproduces the embedded file. Whether the file is the model's tokenizer is the
converter's decision (`choose_embedding` in `gguf-py/gguf/hf_tokenizer_json.py`), and for sentencepiece-style models
it is not a formality. The obvious rule, "embed the pipeline transformers actually runs
(`backend_tokenizer.to_str()`) whenever it differs from the file", was tried and is not safe on its own.
Measured over a sample of 94 popular repos (33 byte-level BPE, 24 sentencepiece BPE, 12 Unigram and 17 WordPiece
with a `tokenizer.json` that loads; 8 without one), on the 180 texts of `../embedded`, with transformers 4.57.6 /
tokenizers 0.22.2 and transformers 5.24.1 / tokenizers 0.23.2:

- With transformers 4.57.6 the loaded tokenizer disagrees with the file for 2 of 85 repos (both sentencepiece BPE).
  With 5.24.1 it disagrees for 14 of 86: 7 of 24 sentencepiece BPE, 5 of 12 Unigram, 2 of 33 byte-level BPE, 0 of 17
  WordPiece. Version 5 rebuilds the pipeline of several tokenizer classes from the vocabulary instead of reading the
  file's.
- The two versions' loaded tokenizers disagree with each other for 17 of the 91 repos both load. "What transformers
  runs" is a property of the transformers version, not of the model.
- Neither side is reliably the model's. For the Llama class (Llama 2, CodeLlama, SOLAR, ELYZA), version
  5's pipeline is Metaspace with `prepend_scheme: first`, which drops sentencepiece's dummy prefix when the text
  starts with a space: `"    x"` is `▁▁▁▁ ▁x` for the model's `tokenizer.model`, for the file and for llama.cpp, and
  `▁▁▁ ▁x` for version 5 (44 of 155 special-free texts differ). For SmolLM2 and StarCoder2 version 5 drops the file's
  `Digits` pre-tokenizer. For flan-t5 it is the file that disagrees with the model's `spiece.model` (14 of 160
  special-free texts) and version 5 that agrees with it on all of them.
- The six probe texts the first guard compared did not show the SmolLM2 / StarCoder2 difference (9 and 13 of 180
  corpus texts), so those files were embedded although transformers 5 disagreed with them. `GUARD_TEXTS` now closes
  that: over the sample, no file passes the guard and then differs from the loaded tokenizer on the corpus.

The rule that follows: the file on disk is embedded when the loaded tokenizer agrees with it on every probe. The
loaded tokenizer's own pipeline is embedded only for a model without such a file and only when a second witness, the
model's sentencepiece file, returns the same ids on every probe that has no added token in it. Anything else is not
embedded and the GGUF is tokenized as before. Over the sample that embeds the file for 83 (4.57.6) and 72 (5.24.1)
repos and the loaded pipeline for 4 each (mt5-small and two Mistral fine-tunes without a `tokenizer.json` under
both; flan-t5-base under 5.24.1; one Llama 2 repo under 4.57.6).

What this leaves native, by design: sentencepiece models that have no `tokenizer.json` and whose loaded pipeline
disagrees with their `tokenizer.model` (vicuna-7b-v1.5, Orca-2); the Llama class when converted with transformers 5;
models that need remote code to load (Baichuan2); Gemma 3, whose file lists an added token (`<image_soft_token>`)
one past the GGUF's vocabulary, which the loader's vocabulary check refuses; and CodeLlama, whose infill tokens
(`▁<PRE>`) the file does not match as text.

Gemma (7b) and Gemma 2 are served. Their GGUF spells token 226 `<0x09>` where the file has the tab itself: the same
byte token, which the vocabulary check accepts for this vocab type (`llama-spm-byte-spelled-raw` and `-wrong` test
the rule on the Llama 2 vocab). Their vocabs are too large to freeze here (a 17 MB and a 34 MB `tokenizer.json`);
converted from `unsloth/gemma-2-2b-it` and `unsloth/gemma-7b` with the embedded file, `llama_tokenize` returned the
file's Hugging Face ids on all 195 texts of this corpus, and the native tokenizer differed on one of them, the text
with a literal U+2581.

## Regenerating

```sh
uv venv --python 3.12 venv && VIRTUAL_ENV=venv uv pip install tokenizers==0.23.2 numpy pyyaml tqdm
venv/bin/python tools/make_embedded_spm_challenge.py <repo root> <hf files dir> <new out dir> <test-tokenizer-toks-embed>
```

`<hf files dir>` holds `<repo with / as _>/tokenizer.json` for each source in `tools/families.json`. Copy the output
here and update the pinned root in `tests/CMakeLists.txt`.
