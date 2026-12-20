# toks challenge, more vocabs of names that had one, and names the converter could not write (CI slice)

The same frozen, checksummed contract as `tests/toks-fixtures/v1`, written by `tests/toks-fixtures/tools/toks_family.py`
(a copy is in `tools/`, with the `specs.json` that reproduces this directory; `tests/toks-fixtures/tools/README.md`
describes the script). `tests/CMakeLists.txt` pins this directory's root (the sha256 of `SHA256SUMS`), `families.cmake`
lists the families with the sha256 of each vocab GGUF, and `check.cmake` verifies both before `test-tokenizer-toks`
runs.

As in `tests/toks-fixtures/families-4`, the 37 vocab GGUFs (199 MB together) are not in the tree: `VOCAB_SHA256SUMS`
pins their bytes, `tests/toks-fixtures/tools/make_vocabs.sh tests/toks-fixtures/families-5 <dir>` rebuilds them from
the pinned Hugging Face revisions without credentials, the tests run when the build is configured with
`-DACI_TOKS_VOCAB_DIR=<dir>` and are reported as skipped otherwise, and the `toks families` CI job runs them all.
`glm-5.3` and `lfm3-1.7b` are converted with transformers 5.27.1, because the pinned 4.57.6 cannot load those repos'
tokenizers; the other 35 with 4.57.6.

## What is here

A fingerprint in `k_verified` covers one vocab, so a model whose converted vocab differs from the one its
pre-tokenizer name was verified on stayed on the native tokenizer. This challenge adds those vocabs for the names
that matter most, and the names whose vocab the converter could not write from tokenizer files.

| pre-tokenizer name | family here | repo the vocab is from | the same vocab and tokenizer.json |
|---|---|---|---|
| `qwen4` | qwen4 | Qwen/Qwen4-35B-A3B (`tokenizer-compat/`) | |
| `glm4` | glm-5.3 | zai-org/GLM-5.3 | GLM-5.3-Flash, GLM-5.2, GLM-5.1, GLM-5, GLM-4.7-Flash |
| `deepseek-v3` | deepseek-v3.1 | deepseek-ai/DeepSeek-V3.1 | V3.1-Base, V3.1-Terminus, V3.2-Exp |
| `deepseek-v3` | deepseek-v3.2 | deepseek-ai/DeepSeek-V3.2 | V3.2-Speciale |
| `deepseek-v3` | deepseek-r1 | deepseek-ai/DeepSeek-R1 | R1-0528 |
| `lfm2` | lfm2-350m | LiquidAI/LFM2-350M | LFM2-700M, LFM2-1.2B |
| `lfm2` | lfm2-2.6b | LiquidAI/LFM2-2.6B | |
| `lfm2` | lfm2-8b-a1b | LiquidAI/LFM2-8B-A1B | LFM2.5-1.2B-Base |
| `lfm2` | lfm2-24b-a2b | LiquidAI/LFM2-24B-A2B | |
| `lfm2` | lfm2-vl-450m | LiquidAI/LFM2-VL-450M | LFM2.5-VL-1.6B |
| `lfm2` | lfm2.5-2.6b | LiquidAI/LFM2.5-2.6B | LFM2.5-8B-A1B, LFM2.5-24B-A2B |
| `lfm2` | lfm3-1.7b | LiquidAI/LFM3-1.7B | |
| `falcon-h1` | falcon-h1-0.5b-instruct, -1.5b-base, -1.5b-instruct, -7b-base, -7b-instruct, -34b-base, -34b-instruct, falcon-h1r-7b, falcon-h1-tiny-90m-instruct | tiiuae/Falcon-H1-* | 1.5B-Deep and 3B, Base and Instruct, are the 1.5B vocabs |
| `a.x-4.0` | a.x-4.0 | skt/A.X-4.0 | |
| `llada-moe`, `bailingmoe2` | llada-moe, llada-moe-bailingmoe2 | inclusionAI/LLaDA-MoE-7B-A1B-Instruct | |
| `llama-v3`, `llama3`, none | llama-v3, llama3-alias, llama3-no-pre | NousResearch/Meta-Llama-3-8B | |
| `exaone` | exaone | LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct | |
| `jais` | jais | ElmehdiSMILI/jais-13b | |
| `dbrx` | dbrx | yujiepan/dbrx-tiny-random | |
| `stablelm2` | stablelm2 | stabilityai/stablelm-2-zephyr-1_6b | |
| `bilge`, `llama-bpe` | bilge, bilge-llama-bpe | merterbak/Kivilcim-Bilge-9B-Instruct-TR | |
| `jina-de`, `jina-es` | jina-de, jina-es | jinaai/jina-embeddings-v2-base-de, -es | |
| `chameleon` | chameleon | NewEden-Forge/chameleon-7b | |
| `tiny_aya` | tiny_aya | itssaharsh/relapse-tiny-aya-base-unlearn-bio | |

The family name is the spec's `pre` in `tools/specs.json`, which names its vocab file; `gguf_pre` there is the
pre-tokenizer name. The models in the last column convert to the same fingerprint from the same `tokenizer.json`, so the family's entry
serves them; they are not judged separately. Qwen 3.5, 3.6 and 3.8, GLM 4.5 to 4.7 and DeepSeek-V3-0324 convert to
the fingerprint their name already had.

Notes on single rows:

- **Templates of their own.** GLM 5 has another post-processor than GLM 4.5, and LFM2.5-2.6B and LFM3 other model,
  post-processor and decoder members than LFM2.5-350M. Their templates are `k_variants` entries, taken by
  fingerprint; the `glm4` and `lfm2` rows of `k_families` are unchanged. The Llama 3 vocab without a pre-tokenizer
  name is a variant of the empty name, whose row is Aquila's, and the Bilge vocab under `llama-bpe` a variant of
  that name.
- **Older names of one tokenizer.** `llama-v3` and `llama3` were written for Llama 3 by converters of April 2024,
  before the name became `llama-bpe`; converters older than the names wrote none. `stablelm2` and `llada-moe` are what
  the converter wrote before a later entry with the same check hash took the tokenizer over (`domyn-edge`,
  `bailingmoe2`). The vocab is the tree's conversion with `tokenizer.ggml.pre` rewritten (`converted_pre` in
  `tools/specs.json`). A GGUF header with each of `llama-v3` and no name was read from a published model and has the
  fingerprint verified here. `jina-de` and `jina-es` were written for two days in May 2024 for what is `jina-v2-de`
  and `jina-v2-es` since; llama-vocab strips the whitespace left of `<mask>` only under the newer names, so their
  rows carry that as an added-token fact.
- **The name published GGUFs carry.** The tree's converter writes `bailingmoe2` for LLaDA-MoE and `bilge` for Bilge.
  A published LLaDA-MoE GGUF has the `bailingmoe2` vocab judged here; the published Bilge GGUF that was found was
  converted without the `bilge` entry and carries `llama-bpe`, so that vocab is judged too (`converted_pre`).
- **Pinned to an older revision.** skt/A.X-4.0 is pinned to the last revision whose `tokenizer_config.json` agrees
  with its `tokenizer.json`; the newer one gives two tokens ids past the vocabulary and the converter refuses it. The
  `tokenizer.json` is the same file in both.
- **DeepSeek-V3.2.** The converter refuses the repo's `tokenizer_config.json` and asks for `add_bos_token: true`;
  the spec makes that edit (`tokenizer_config`).
- **Repos that stand in for a gated one.** `exaone`, `jais`, `bilge`, `chameleon` and `tiny_aya` are named after
  gated repos. The repos used here are public and ship the byte-identical `tokenizer.json`: the gated repo's file
  metadata, which is public, gives the same git blob id or LFS sha256. For `dbrx` the original repos are no longer
  reachable, so no such proof exists; the vocab is from the most widely copied public `tokenizer.json`, and only a
  GGUF with exactly this vocab is served.

## Speed class

toks has no compiled template for the pre-tokenizers of `falcon-h1`, `stablelm2`, `bilge` (under either name),
`chameleon` and `tiny_aya` and runs them on its generic engine; the load log says so (`generic engine` in the `tokenizer backend` line). They
are here because the generic engine is still faster than the native tokenizer on the same text and returns the
Hugging Face ids, which the native tokenizer does not for `falcon-h1`, `tiny_aya` and Bilge under `llama-bpe`. The other families run on
compiled templates.

## Provenance

- Reference: Hugging Face tokenizers 0.23.2 on each family's own `tokenizer.json` (sha256s in `MANIFEST.json`).
- Texts: 132. The first 109 are the texts of `tests/toks-fixtures/families-2` of at most 256 bytes and its first text
  over 1 KiB, in order. The other 23 are seeded strings: from the families' own added tokens (glued to text, alone,
  doubled and around whitespace), from the tokens of their added-token facts and the tokens llama-vocab re-types at
  load, and from the tokens a GGUF types as control or user-defined that its `tokenizer.json` does not list as
  added. Families with the same tokens share a string. Every family is judged on all 132.
- Before a family was accepted it was also judged on strings holding every one of its added tokens and every such
  GGUF-only token. Those strings are not frozen here.
- Modes and rules (R1-llama-bos-eos, R2-gguf-special-labels) are those of `tests/toks-fixtures/v1`, with the token
  types, BOS/EOS ids and BOS/EOS defaults as llama-vocab resolves them. R1 adds a BOS for 23 families and an EOS
  for the two jina families; R2 changes the special flag of added tokens in 9. `MANIFEST.json` has both per family.
- For the Llama 3 vocab without a pre-tokenizer name, `jina-de` and `jina-es` the native tokenizer differs from toks
  on a load-time probe, so their canary compares toks with golden Hugging Face ids (`k_golden`).

## Negative controls

Every toks run plants one corrupted expected id and must report it. The native tokenizer misses texts on 17 of the
37 vocabs; each of those has a `native-fails` test. On the other 20 the native tokenizer passes this challenge too.

## Not here

Candidates that were judged and left out, with the reason, are in the result matrix of the run that wrote this
directory, not in the tree. In short: a vocab whose GGUF types tokens as added that its `tokenizer.json` does not
list (Hunyuan-A13B's `<|extra_204|>`, the Qwen 3.5 base models' `<think>`) is not exact on those strings and is not
served; toks 0.3.4 refuses the tokenizers of `minerva-7b`, `sarvam-moe`,
`soprano`, `nemotron-3.5-embed`, `whitespace`, `jais-2` and `tekken-num3`.
