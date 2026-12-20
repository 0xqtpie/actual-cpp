# toks challenge, embedded tokenizer.json

A frozen, checksummed statement of what `llama_tokenize` must return for a GGUF that carries its model's own
`tokenizer.json` in `tokenizer.huggingface.json` (the embedded route of `src/llama-toks.cpp`). Like the other
challenges in this directory, the build under test cannot change it: `tests/CMakeLists.txt` pins this directory's root
(the sha256 of `SHA256SUMS`) and the sha256 of each base vocab, and `check.cmake` verifies both.

No GGUF with an embedded file is committed. Each test builds its own: `check.cmake` unpacks the family's
`tokenizer.json`, `test-tokenizer-toks-embed` writes a vocab-only GGUF from a base vocab in `models/`, that file and
the recorded canary, and `test-tokenizer-toks` judges it.

## Provenance

- Reference: Hugging Face tokenizers 0.23.2 on each family's own `tokenizer.json`, unchanged, fetched without
  authentication at the revision in `MANIFEST.json` and stored as `tokenizers/<name>.tar.xz` (its sha256 is there too).
- Base vocabs: `models/ggml-vocab-gpt-2.gguf` and `models/ggml-vocab-bert-bge.gguf` as they were;
  `models/ggml-vocab-t5-small.gguf` is new, written by `convert_hf_to_gguf.py --vocab-only --no-tokenizer-json` from
  `google-t5/t5-small` at the same revision.
- `canary/<name>.gguf` holds the three `tokenizer.huggingface.canary.*` keys, written by the converter's own code
  (`gguf-py/gguf/hf_tokenizer_json.py`).
- Corpus: the 157 texts of `tests/toks-fixtures/v1/corpus.bin` plus 23 texts in `EXTRA_TEXTS` of the generator: the
  families' special tokens inside and beside text, accents, full-width and CJK text, whitespace, a 300-byte word.

| family | vocab type | hf model | base vocab | tokenizer.json |
|---|---|---|---|---|
| gpt2 | BPE | byte-level BPE | `ggml-vocab-gpt-2.gguf` | `openai-community/gpt2` |
| bert-bge | WPM | WordPiece | `ggml-vocab-bert-bge.gguf` | `BAAI/bge-small-en-v1.5` |
| bert-bge-retyped | WPM | WordPiece | the same, `[MASK]` (id 103) retyped USER_DEFINED | the same |
| t5-small | UGM | Unigram | `ggml-vocab-t5-small.gguf` | `google-t5/t5-small` |

## Modes and rules

The modes and the two rules are those of `tests/toks-fixtures/v1`: plain is hf `encode(text,
add_special_tokens=False)` with no deviation allowed; nonspecial is R2 (hf with each added token's special flag set
from the token type, `encode_special_tokens=True`); llama_default is R1 (the plain ids wrapped in the BOS / EOS / SEP
llama.cpp adds). Two things differ here:

- R2 takes the token types llama.cpp ends up with after loading the test GGUF, not the file's
  `tokenizer.ggml.token_type`: the loader retypes some tokens (an end-of-turn token that is not CONTROL, for example),
  and those types are what the native `parse_special = false` goes by. The generator builds each test GGUF, loads it
  and reads the types back (`test-tokenizer-toks-embed --types`).
- R1 changes no text in this slice: for these families llama.cpp adds what the file's post-processor adds
  (`[CLS]` ... `[SEP]` for bert-bge, `</s>` for t5-small, nothing for gpt2).

R2 changes 2 texts for bert-bge-retyped and none elsewhere.

## Tests

`test-tokenizer-toks-embedded-*` in `tests/CMakeLists.txt`:

- `gpt2`, `bert-bge`, `t5-small` (and `-chunked`): the backend must be the embedded file and every id exact; a
  planted corrupted expected id must be caught.
- `bert-bge-retyped`, `bert-bge-unflagged`: the special flags come from the GGUF types in both directions. In the
  second the embedded file says `[MASK]` is not special and the GGUF says CONTROL; the ids must be those of the
  unedited vocab.
- `gpt2-no-canary`, `t5-small-no-canary`: without recorded ids the canary is the native tokenizer. gpt2 agrees and is
  served; t5-small's native tokenizer differs from hf on the probes, so the file is not used.
- Negative controls, each of which must log the refusal and fall back: `gpt2-token-edited` and
  `bert-bge-token-edited` (one GGUF token renamed), `gpt2-token-retyped` (a vocabulary token typed CONTROL in the
  GGUF, which the file does not list as an added token), `gpt2-wrong-file` (another model's `tokenizer.json`),
  `gpt2-canary-wrong` (one recorded id changed), `spm-wrong-file` (gpt2's file on a sentencepiece BPE vocab; that
  vocab type has its own challenge in `../embedded-spm`). gpt2 falls back to the rebuilt route with every id still
  exact unless its vocab changed; the others fall back to the native tokenizer.
- `bert-bge-aci-toks-0`: `ACI_TOKS=0` keeps the GGUF native. `bert-bge-native-fails`, `t5-small-native-fails`: the
  native tokenizers miss this challenge (10 and 2 of 180 texts in plain mode), so it tells the two apart.

## Regenerating

```sh
uv venv --python 3.12 venv && VIRTUAL_ENV=venv uv pip install tokenizers==0.23.2 numpy pyyaml tqdm
venv/bin/python tools/make_embedded_challenge.py <repo root> <hf files dir> <new out dir> <test-tokenizer-toks-embed>
```

`<hf files dir>` holds `<repo with / as _>/tokenizer.json` for each source in `tools/families.json`. Copy the output
here and update the pinned root in `tests/CMakeLists.txt`.
