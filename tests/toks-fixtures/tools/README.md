# Adding toks families with `toks_family.py`

`toks_family.py` takes a list of `(pre-tokenizer name, Hugging Face repo, revision)` and does everything that used to be
written by hand for a new toks family (`src/llama-toks.cpp`): the `k_families` template with the family's added-token
facts, the `k_verified` fingerprint, the golden canary ids when they are needed, and a new frozen challenge directory
with its test list. A family is
kept only when `llama_tokenize` returns exactly the ids of Hugging Face tokenizers 0.23.2 for every text of the
candidate challenge in all three modes, whole and in 1 KiB parts. Everything else is reported and left out.

## Setup

Two Python environments, so the reference does not depend on what the converter needs:

```sh
uv venv --python 3.12 ref  && uv pip install --python ref/bin/python tokenizers==0.23.2 numpy pyyaml tqdm
uv venv --python 3.12 conv && uv pip install --python conv/bin/python -r requirements/requirements-convert_hf_to_gguf.txt
cmake -B build && cmake --build build -j8 --target test-tokenizer-toks test-tokenizer-0
```

Downloads are unauthenticated. A repo that answers 401 or 403 is recorded as `gated`. Only tokenizer and config files
are downloaded, never a repo's code, and the converter runs offline.

## Run

```sh
ref/bin/python tests/toks-fixtures/tools/toks_family.py survey \
    --specs specs.json --work <work dir> --out matrix.json --converter-python conv/bin/python [--land families-N]
```

`specs.json` is a list of objects; `pre` and `repo` are enough for most families:

```json
[
  {"pre": "smollm", "repo": "HuggingFaceTB/SmolLM-135M"},
  {"pre": "aquila", "repo": "BAAI/Aquila-7B", "revision": "24caff099d1ed30850b0e8e3a40250af73f93346",
   "vocab": "models/ggml-vocab-aquila.gguf", "gguf_pre": ""}
]
```

A pre-tokenizer name can have several vocabs (the sizes of one model family, a later model that kept the name). `pre`
names a spec's download and its vocab file `ggml-vocab-<pre>.gguf`, so a second vocab of a name takes a name of its
own there and gives the pre-tokenizer name in `gguf_pre`:

```json
[
  {"pre": "glm-5.3", "gguf_pre": "glm4", "repo": "zai-org/GLM-5.3"},
  {"pre": "qwen4", "repo": "Qwen/Qwen4-35B-A3B", "tokenizer_dir": "tokenizer-compat"},
  {"pre": "llama-v3", "repo": "NousResearch/Meta-Llama-3-8B", "converted_pre": "llama-bpe"}
]
```

Keys for the conversions that need more than the tokenizer files at the top of a repo:

| key | use |
|---|---|
| `tokenizer_dir` | the repo keeps its `tokenizer.json` in a directory (Qwen4's `tokenizer-compat`); it is downloaded to the same path |
| `placeholders` | weight files a converter class only checks for the presence of (Soprano's `decoder.pth`); created empty, never downloaded |
| `converted_pre` | the vocab is to carry a name other converter versions wrote for a tokenizer the tree's converter names `converted_pre`; the vocab's `tokenizer.ggml.pre` is rewritten to `gguf_pre` (default `pre`), or dropped when that is empty (converters older than the names) |
| `tokenizer_config` | members to set in the downloaded `tokenizer_config.json`, for a repo whose file the converter refuses with an instruction to edit it (DeepSeek-V3.2's `add_bos_token`) |
| `converter_args` | more `convert_hf_to_gguf.py` arguments |
| `reference` | `"loaded"` for a model whose `tokenizer_config.json` adds added tokens, or changes their flags, that its `tokenizer.json` does not have (below) |

### Which tokenizer is the reference

The reference is Hugging Face tokenizers 0.23.2 on the repo's `tokenizer.json`. A model is trained and served with the
tokenizer transformers loads, though, and for some models `tokenizer_config.json` adds added tokens that
`tokenizer.json` does not list (Qwen 3.5's `<tts_text_eod>`), which the converter writes into the GGUF. For those,
`"reference": "loaded"` takes the loaded fast tokenizer's backend
(`AutoTokenizer.from_pretrained(dir).backend_tokenizer`, run with tokenizers 0.23.2) as the reference, and holds the
family as `hf-files-disagree` unless all of this is true: both converter Pythons (transformers 4.57.6 and 5.27.1)
load it; what the first loads has the normalizer, pre-tokenizer, model and decoder of `tokenizer.json`; the two give the
same ids on the whole candidate challenge and on the family's own token strings; and the loaded tokenizer and the
plain file give the same ids on every one of those texts that holds none of the tokens only the loaded one has. The
matrix and the challenge's `MANIFEST.json` record the reference of each family.

Without `--land` the script only reports: it writes `matrix.json` and restores `src/llama-toks.cpp`. With
`--land families-N` it leaves the rows of the passing families in `src/llama-toks.cpp`, writes
`tests/toks-fixtures/families-N` (which must not exist: a frozen challenge is never rewritten in place) and prints the
challenge root. Then add one line to `tests/CMakeLists.txt`:

```cmake
toks_generated_challenge(families-N <root>)
```

and a `README.md` to the new directory. Vocabs that the converter wrote are in `<work dir>/vocabs` with a `SHA256SUMS`
manifest. They are not added to the tree: the challenge pins their bytes in `VOCAB_SHA256SUMS`, their tests run when
the build is configured with `-DACI_TOKS_VOCAB_DIR=<work dir>/vocabs` and are reported as skipped otherwise. A family
given an existing `models/ggml-vocab-*.gguf` with `"vocab"` gets tests that always run.

The converter is run with `--no-tokenizer-json`: a GGUF that embeds its `tokenizer.json` is served from that file, and
these families are for GGUFs that do not.

## Rebuilding a challenge's vocabs

```sh
tests/toks-fixtures/tools/make_vocabs.sh tests/toks-fixtures/families-N [more challenge directories] <dir>
```

creates the two converter environments, runs `toks_family.py vocabs` on each challenge's pinned `tools/specs.json` and
fails unless every vocab in `VOCAB_SHA256SUMS` is reproduced byte for byte. CI runs it on a cache miss
(`.github/actions/toks-families`) and then runs the tokenizer tests with `ACI_TOKS_VOCAB_DIR`; add a new challenge's
directory to that action.

## What each step decides

| step | outcome recorded in the matrix |
|---|---|
| download at the pinned revision | `gated`, `no-source-repo`, `no-tokenizer-json` |
| `tokenizer.json` against `tokenizer_config.json` | `hf-files-disagree` when `added_tokens_decoder` gives an added token another content, `lstrip`, `rstrip` or `single_word` than `tokenizer.json`: transformers applies the former, so the file alone is not the tokenizer the model is used with (mmBERT's `<mask>`) |
| `convert_hf_to_gguf.py --vocab-only` | `convert-failed` with the converter's error, or when it gives the tokenizer another pre-tokenizer name |
| the vocab is not BPE for llama-vocab | `not-bpe` (the toks route only serves BPE vocabs) |
| the added-token facts (below) | written into the family's row |
| the family's row is not the one its pre-tokenizer name already has | the family gets a `k_variants` entry, taken by fingerprint, and the name's `k_families` row stays (`variant_of` in the matrix) |
| same tokenizer.json and fingerprint as an earlier spec | `same-vocab`: one entry serves both, only the first is kept |
| an entry in the tree already serves the vocab | `already-verified`, after it passed the candidate challenge against its own tokenizer.json like any other |
| load with the family's row and fingerprint | `toks-refused` with toks's diagnostic; `rebuild-refused` when `src/llama-toks.cpp` cannot rebuild the tokenizer |
| load-time canary | `canary_special_text` is cleared when only special-token text as plain text differs from the native tokenizer; golden ids from Hugging Face replace the native comparison when the native tokenizer differs on a probe |
| candidate challenge, whole and in 1 KiB parts | `ids-differ` with a minimized failing text and its Hugging Face ids, or `verified-now` |

The candidate challenge is a slice of `tests/toks-fixtures/families-2` plus, for each family, one seeded string built
from its own added tokens, one from the tokens whose text its GGUF stores differently from `tokenizer.json`, and one
from the tokens of its added-token facts and the tokens llama-vocab re-types at load, and one from the tokens its
GGUF types as control or user-defined that `tokenizer.json` does not list as added tokens (the converter retypes tokens
that look special, and takes others from `tokenizer_config.json`; `llama_tokenize` matches such a token whole, Hugging
Face tokenizes its text). Before a family passes it is also judged, once, on strings that hold every one of its added
tokens and every such GGUF-only token; those are not frozen. The
expected ids follow the two rules of `tests/toks-fixtures/v1` (R1 and R2), with the token types, the BOS/EOS ids and
the BOS/EOS defaults as llama-vocab resolves them.

## Added-token facts

A GGUF does not carry everything Hugging Face knows about an added token, and llama-vocab changes some token types by
their text when it loads a vocab. The generator writes what is missing into the family's row (`toks_family::added`), as
a JSON array of `[GGUF token text, letters]` or `[GGUF token text, letters, Hugging Face's spelling]`:

| letters | meaning | example |
|---|---|---|
| `l`, `r`, `w` | the added token's `lstrip`, `rstrip`, `single_word` in `tokenizer.json` | RoBERTa's `<mask>` (`l`), Phi-4-mini's `<\|user\|>` (`r`) |
| `v` | an ordinary vocabulary token (the GGUF types it NORMAL, `tokenizer.json` has no added token for it) that llama-vocab re-types as a control token by its text; the rebuilt tokenizer leaves it in the vocabulary | `</s>` in the Qwen vocabularies, `<PRE>` in Poro |
| third member | the `tokenizer.json` spelling of an added token whose text the converter rewrote (it stores `decode(encode(content))`) | Falcon3's `Ċ` and `ĉ`, stored as a newline and a tab |

A row with facts takes `lstrip` and `rstrip` from them alone. A row without the member keeps taking them from the
token attributes llama-vocab sets. The native tokenizer does not read the facts, so on these vocabs it differs from
Hugging Face where a fact applies; the challenge's `native-fails` test and, when a load-time probe differs, golden
canary ids record that.

Rule R2 uses the token types llama-vocab ends up with, with one exception that `tests/toks-fixtures/laya` froze: a
token the GGUF types USER_DEFINED stays a non-special added token when llama-vocab also types it as a control token by
its text (deepseek-coder's FIM tokens, `</s>` in Laya and granite-embed-multi-311m). Hugging Face has such a token as
a non-special added token and the rebuilt tokenizer matches it with `parse_special = false`; the native tokenizer does
not.

## Judging a served family again

`"reverify": true` in a spec judges a family that is already in `k_verified` again, with the row it has, and adds it
to the new challenge: after a change to how tokenizers are rebuilt, or to freeze texts its first challenge did not
have. `"reverify": "row"` also writes the family's row again, with its added-token facts.
