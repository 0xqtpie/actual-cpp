# toks challenge, Qwen 3.5 and 3.6 against the tokenizer transformers loads (CI slice)

The same frozen, checksummed contract as `tests/toks-fixtures/v1`, written by `tests/toks-fixtures/tools/toks_family.py`
(a copy is in `tools/`, with the `specs.json` that reproduces this directory). `tests/CMakeLists.txt` pins this
directory's root, `families.cmake` lists the families with the sha256 of each vocab GGUF, and `check.cmake` verifies
both before `test-tokenizer-toks` runs. As in `tests/toks-fixtures/families-4`, the three vocab GGUFs (33 MB together)
are not in the tree: `VOCAB_SHA256SUMS` pins their bytes, `tests/toks-fixtures/tools/make_vocabs.sh` rebuilds them,
their tests run with `-DACI_TOKS_VOCAB_DIR=<dir>`, and the `toks families` CI job runs them all.

## Why these three

Qwen 3.5 and Qwen 3.6 convert to the vocab fingerprint that was verified on Qwen 3.8 (`0xc2803fa7246573ef`), so
their GGUFs have been served through toks since that row landed, without a test of their own. Their `tokenizer.json`
is not Qwen 3.8's: it does not list seven added tokens (`<|audio_start|>`, `<|audio_end|>`, `<tts_pad>`,
`<tts_text_bos>`, `<tts_text_eod>`, `<tts_text_bos_single>`, `<|audio_pad|>`; eleven for the base models, which also
lack `<think>` and the tool-call tokens). `tokenizer_config.json` adds them, transformers loads them, and the
converter writes them into the GGUF as control tokens. So `llama_tokenize` returns one id for `<tts_text_eod>`, as
transformers does, where `tokenizer.json` read alone gives six.

## The reference

A model is trained and served with the tokenizer transformers loads. Every family here is checked against that:
the loaded fast tokenizer's backend (`AutoTokenizer.from_pretrained(dir).backend_tokenizer`), run with Hugging Face
tokenizers 0.23.2. The generator accepted it as the reference only because all of this held (`"reference": "loaded"`
in `tools/specs.json`; `tests/toks-fixtures/tools/README.md` has the rule):

- transformers 4.57.6 and 5.27.1 both load the tokenizer, and the two give the same ids on every text of this
  challenge, on the canary probes and on the strings holding every added token;
- what 4.57.6 loads has the normalizer, pre-tokenizer, model and decoder of `tokenizer.json` and differs from it in
  added tokens only;
- on every one of those texts that holds none of the tokens only the loaded tokenizer has, the loaded tokenizer and
  `tokenizer.json` read alone give the same ids.

`MANIFEST.json` records the reference of each family. No table row was added or changed for these families: they are
checked with the `qwen35` row and fingerprint they are served with (`"reverify": true`).

## Families

| family | repo | pre-tokenizer name |
|---|---|---|
| qwen3.5-9b | Qwen/Qwen3.5-9B (the same `tokenizer.json` in Qwen 3.5 0.8B to 397B) | `qwen35` |
| qwen3.6-35b-a3b | Qwen/Qwen3.6-35B-A3B (the same file as Qwen 3.5, also in Qwen3.6-27B) | `qwen35` |
| qwen3.5-35b-a3b-base | Qwen/Qwen3.5-35B-A3B-Base (the same file in Qwen3.5-0.8B-Base) | `qwen35` |

toks runs all three on a compiled SIMD template (the Qwen 3.8 one).

## Provenance

- Texts: 110. The first 109 are the texts of `tests/toks-fixtures/families-2` of at most 256 bytes and its first text
  over 1 KiB, in order. The last is a seeded string of the families' added tokens; it holds two of the tokens that
  `tokenizer.json` does not list.
- Modes and rules (R1-llama-bos-eos, R2-gguf-special-labels) are those of `tests/toks-fixtures/v1`.
- Negative controls: every toks run plants one corrupted expected id and must report it. The native tokenizer misses
  texts on all three vocabs (it skips the NFC step), and each has a `native-fails` test.
