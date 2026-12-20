#!/usr/bin/env python3
"""Add a model's Hugging Face tokenizer.json to an existing GGUF, or report which tokenizer backend a GGUF gets.

A GGUF that carries tokenizer.huggingface.json and recorded Hugging Face ids (tokenizer.huggingface.canary.*) is
tokenized through toks from that file, with no per-model code (gguf/hf_tokenizer_json.py has the keys). The converter
writes them for a new conversion; this adds them to a GGUF that exists:

    gguf_embed_tokenizer.py model.gguf --model-dir <the model's Hugging Face directory>
    gguf_embed_tokenizer.py model.gguf --repo <org/name> --revision <commit>
    gguf_embed_tokenizer.py --check model.gguf [more.gguf ...]

What it guarantees, or it changes nothing and says why:

  - the file embedded is the one the converter would embed: hf_tokenizer_json.choose_embedding, the same guard
  - the file describes the GGUF's own vocab the way the loader checks it (hf_tokenizer_json.vocab_refusal), and
    Hugging Face tokenizers reproduces the ids it records (canary_refusal)
  - with --llama-tokenize (or LLAMA_TOKENIZE, or llama-tokenize on PATH) the loader itself is run on the new metadata
    before the GGUF is touched and must choose the embedded file. toks refuses a tokenizer.json it cannot reproduce,
    and only the loader can say whether it accepts this one, so without that binary nothing is written unless
    --no-load-check accepts the remaining risk: a GGUF whose embedded file is refused at load, with a warning, and
    tokenized as it was before
  - every other key, the tensor descriptions and the tensor data keep their bytes; the data keeps its alignment

The metadata sits in front of the tensor data, so adding to it moves the data: the format leaves no room, and the
file is rewritten once, sequentially, into a temporary file beside it that then replaces it (an atomic rename; an
interrupted run leaves the original). It needs as much free space as the file. A split GGUF keeps its metadata in
its first part: only that part is rewritten, and any part may be named on the command line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import mmap
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from gguf import hf_tokenizer_json  # noqa: E402
from gguf.constants import GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUFValueType, Keys  # noqa: E402

logger = logging.getLogger("gguf-embed-tokenizer")

HF_KEYS = (Keys.Tokenizer.HF_JSON, Keys.Tokenizer.HF_CANARY_TEXTS, Keys.Tokenizer.HF_CANARY_IDS,
           Keys.Tokenizer.HF_CANARY_SOURCE)
SPLIT_NAME = re.compile(r"^(?P<stem>.*)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$")
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                   "tokenizer.model", "spiece.model", "sentencepiece.bpe.model", "vocab.json", "merges.txt", "vocab.txt",
                   "config.json", "chat_template.jinja"]

_SCALARS = {
    GGUFValueType.UINT8: "<B", GGUFValueType.INT8: "<b", GGUFValueType.UINT16: "<H", GGUFValueType.INT16: "<h",
    GGUFValueType.UINT32: "<I", GGUFValueType.INT32: "<i", GGUFValueType.FLOAT32: "<f", GGUFValueType.BOOL: "<?",
    GGUFValueType.UINT64: "<Q", GGUFValueType.INT64: "<q", GGUFValueType.FLOAT64: "<d",
}


class Refused(Exception):
    """The tool cannot guarantee the result; nothing was changed."""


# ---- reading a GGUF's layout without touching its tensor data --------------------------------------------------------

@dataclass
class KV:
    key: str
    vtype: int
    start: int        # of the key's length field
    value_start: int  # after the value type
    end: int


@dataclass
class Layout:
    path: str
    size: int
    version: int
    n_tensors: int
    kvs: list[KV]
    infos_start: int   # tensor descriptions: [infos_start, infos_end)
    infos_end: int
    alignment: int
    data_offset: int
    by_key: dict[str, KV] = field(default_factory=dict)

    @property
    def kv_start(self) -> int:
        return 24


class Scanner:
    """Walks the header, the key/value section and the tensor descriptions of a little-endian GGUF v2/v3."""

    def __init__(self, buf: Any, size: int, path: str):
        self.buf, self.size, self.path = buf, size, path

    def need(self, off: int, n: int) -> None:
        if off < 0 or n < 0 or off + n > self.size:
            raise Refused(f"{self.path}: truncated or malformed GGUF (needs {n} bytes at {off}, the file has {self.size})")

    def u32(self, off: int) -> int:
        self.need(off, 4)
        return struct.unpack_from("<I", self.buf, off)[0]

    def u64(self, off: int) -> int:
        self.need(off, 8)
        return struct.unpack_from("<Q", self.buf, off)[0]

    def string_end(self, off: int) -> int:
        n = self.u64(off)
        self.need(off + 8, n)
        return off + 8 + n

    def value_end(self, vtype: int, off: int, depth: int = 0) -> int:
        try:
            vt = GGUFValueType(vtype)
        except ValueError:
            raise Refused(f"{self.path}: unknown value type {vtype} at byte {off}") from None
        if vt == GGUFValueType.STRING:
            return self.string_end(off)
        if vt == GGUFValueType.ARRAY:
            if depth > 4:
                raise Refused(f"{self.path}: arrays nested too deeply at byte {off}")
            item = self.u32(off)
            count = self.u64(off + 4)
            off += 12
            if item in _SCALARS:
                n = struct.calcsize(_SCALARS[GGUFValueType(item)]) * count
                self.need(off, n)
                return off + n
            for _ in range(count):
                off = self.value_end(item, off, depth + 1)
            return off
        n = struct.calcsize(_SCALARS[vt])
        self.need(off, n)
        return off + n

    def scan(self) -> Layout:
        if self.u32(0) != GGUF_MAGIC:
            raise Refused(f"{self.path}: not a GGUF file")
        version = self.u32(4)
        if version & 0xffff == 0:
            raise Refused(f"{self.path}: a big-endian GGUF; this tool writes little-endian files only")
        if version not in (2, 3):
            raise Refused(f"{self.path}: GGUF version {version} is not supported (2 and 3 are)")
        n_tensors, n_kv = self.u64(8), self.u64(16)
        off = 24
        kvs: list[KV] = []
        for _ in range(n_kv):
            start = off
            off = self.string_end(off)
            try:
                key = bytes(self.buf[start + 8:off]).decode("utf-8")
            except UnicodeDecodeError:
                raise Refused(f"{self.path}: a key at byte {start} is not UTF-8") from None
            vtype = self.u32(off)
            end = self.value_end(vtype, off + 4)
            kvs.append(KV(key, vtype, start, off + 4, end))
            off = end
        by_key = {kv.key: kv for kv in kvs}
        if len(by_key) != len(kvs):
            raise Refused(f"{self.path}: a key repeats")
        infos_start = off
        for _ in range(n_tensors):
            off = self.string_end(off)
            n_dims = self.u32(off)
            if n_dims > 8:
                raise Refused(f"{self.path}: a tensor with {n_dims} dimensions at byte {off}")
            off += 4 + 8 * n_dims + 4 + 8
            self.need(off, 0)
        layout = Layout(self.path, self.size, version, n_tensors, kvs, infos_start, off, GGUF_DEFAULT_ALIGNMENT, 0, by_key)
        if "general.alignment" in by_key:
            alignment = read_value(self.buf, by_key["general.alignment"])
            if not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
                raise Refused(f"{self.path}: general.alignment {alignment!r} is not a power of two")
            layout.alignment = alignment
        layout.data_offset = -(-off // layout.alignment) * layout.alignment
        if n_tensors and layout.data_offset > self.size:
            raise Refused(f"{self.path}: truncated before its tensor data")
        return layout


def read_value(buf: Any, kv: KV) -> Any:
    """The value of a scalar, string, or array of scalars or strings (strings decoded with surrogateescape)."""
    def string(off: int) -> tuple[str, int]:
        n = struct.unpack_from("<Q", buf, off)[0]
        return bytes(buf[off + 8:off + 8 + n]).decode("utf-8", "surrogateescape"), off + 8 + n

    vt = GGUFValueType(kv.vtype)
    off = kv.value_start
    if vt == GGUFValueType.STRING:
        return string(off)[0]
    if vt == GGUFValueType.ARRAY:
        item, count = struct.unpack_from("<IQ", buf, off)
        off += 12
        if item == GGUFValueType.STRING:
            out = []
            for _ in range(count):
                text, off = string(off)
                out.append(text)
            return out
        if item in _SCALARS:
            fmt = _SCALARS[GGUFValueType(item)]
            return list(struct.unpack_from(f"<{count}{fmt[1]}", buf, off))
        raise Refused(f"{kv.key}: an array of arrays is not something this tool reads")
    return struct.unpack_from(_SCALARS[vt], buf, off)[0]


class Opened:
    """A GGUF mapped read-only, with its layout."""

    def __init__(self, path: str):
        self.path = path
        self.file = open(path, "rb")
        self.size = os.fstat(self.file.fileno()).st_size
        if self.size < 24:
            self.file.close()
            raise Refused(f"{path}: not a GGUF file")
        self.map = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            self.layout = Scanner(self.map, self.size, path).scan()
        except BaseException:
            self.close()
            raise

    def get(self, key: str, default: Any = None) -> Any:
        kv = self.layout.by_key.get(key)
        return default if kv is None else read_value(self.map, kv)

    def close(self) -> None:
        self.map.close()
        self.file.close()

    def __enter__(self) -> "Opened":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ---- writing ----------------------------------------------------------------------------------------------------------

def _string(data: bytes) -> bytes:
    return struct.pack("<Q", len(data)) + data


def encode_hf_keys(tokenizer_json: bytes, texts: Sequence[str], ids: Sequence[int], source: str) -> bytes:
    """The four keys as GGUF key/value bytes, in the layout gguf.GGUFWriter gives them."""
    def key(name: str, vtype: GGUFValueType) -> bytes:
        return _string(name.encode("utf-8")) + struct.pack("<I", vtype)

    out = key(Keys.Tokenizer.HF_JSON, GGUFValueType.STRING) + _string(tokenizer_json)
    out += key(Keys.Tokenizer.HF_CANARY_TEXTS, GGUFValueType.ARRAY) + struct.pack("<IQ", GGUFValueType.STRING, len(texts))
    out += b"".join(_string(text.encode("utf-8")) for text in texts)
    out += key(Keys.Tokenizer.HF_CANARY_IDS, GGUFValueType.ARRAY) + struct.pack("<IQ", GGUFValueType.INT32, len(ids))
    out += struct.pack(f"<{len(ids)}i", *ids)
    out += key(Keys.Tokenizer.HF_CANARY_SOURCE, GGUFValueType.STRING) + _string(source.encode("utf-8"))
    return out


def new_metadata(src: Opened, added: bytes, drop: Sequence[str], n_added: int, with_tensors: bool = True) -> bytes:
    """Header, key/value section and tensor descriptions with the keys in drop left out and added appended; every
    kept key's bytes are the source's. with_tensors False gives a metadata-only GGUF."""
    lay = src.layout
    kept = [kv for kv in lay.kvs if kv.key not in drop]
    n_tensors = lay.n_tensors if with_tensors else 0
    out = bytearray(struct.pack("<IIQQ", GGUF_MAGIC, lay.version, n_tensors, len(kept) + n_added))
    for kv in kept:
        out += src.map[kv.start:kv.end]
    out += added
    if with_tensors:
        out += src.map[lay.infos_start:lay.infos_end]
    return bytes(out)


def _copy_range(src_path: str, dst: Any, offset: int, count: int) -> None:
    """Append count bytes of the source from offset to dst, in the kernel where the platform can."""
    done = 0
    with open(src_path, "rb", buffering=0) as src:
        if hasattr(os, "copy_file_range"):
            try:
                while done < count:
                    n = os.copy_file_range(src.fileno(), dst.fileno(), min(count - done, 1 << 30), offset + done)
                    if n == 0:
                        break
                    done += n
            except OSError:
                pass  # another filesystem, or not supported there: the plain loop finishes the copy
        src.seek(offset + done)
        dst.seek(0, os.SEEK_END)
        while done < count:
            chunk = src.read(min(count - done, 16 << 20))
            if not chunk:
                raise Refused("the source file shrank while it was being copied")
            dst.write(chunk)
            done += len(chunk)


def _same_bytes(a: Any, a_off: int, b: Any, b_off: int, count: int) -> bool:
    step = 8 << 20
    for at in range(0, count, step):
        n = min(step, count - at)
        if a[a_off + at:a_off + at + n] != b[b_off + at:b_off + at + n]:
            return False
    return True


def verify_rewrite(src: Opened, out_path: str, drop: Sequence[str], added: bytes, verify_data: str) -> None:
    """The rewritten file must be the source with the keys changed and nothing else: raises Refused otherwise."""
    with Opened(out_path) as out:
        a, b = src.layout, out.layout
        kept = [kv for kv in a.kvs if kv.key not in drop]
        if b.version != a.version or b.n_tensors != a.n_tensors or b.alignment != a.alignment or \
                len(b.kvs) != len(kept) + len(HF_KEYS):
            raise Refused("verification failed: the rewritten header differs")
        for old, new in zip(kept, b.kvs):
            if old.key != new.key or src.map[old.start:old.end] != out.map[new.start:new.end]:
                raise Refused(f"verification failed: key {old.key} changed")
        if out.map[b.kvs[len(kept)].start:b.infos_start] != added or [kv.key for kv in b.kvs[len(kept):]] != list(HF_KEYS):
            raise Refused("verification failed: the added keys were not written as intended")
        if src.map[a.infos_start:a.infos_end] != out.map[b.infos_start:b.infos_end]:
            raise Refused("verification failed: the tensor descriptions changed")
        n_data = a.size - a.data_offset if a.n_tensors else 0
        if b.data_offset % b.alignment or (a.n_tensors and b.size - b.data_offset != n_data):
            raise Refused("verification failed: the tensor data moved off its alignment or changed size")
        if any(out.map[b.infos_end:min(b.data_offset, b.size)]):
            raise Refused("verification failed: the padding before the tensor data is not zero")
        if verify_data == "full":
            if not _same_bytes(src.map, a.data_offset, out.map, b.data_offset, n_data):
                raise Refused("verification failed: the tensor data changed")
        elif verify_data == "sample" and n_data:
            window = 1 << 20
            rng = random.Random(n_data)
            starts = [0, max(0, n_data - 4 * window)] + [rng.randrange(0, max(1, n_data - window)) for _ in range(32)]
            for at in starts:
                n = min(4 * window if at in starts[:2] else window, n_data - at)
                if src.map[a.data_offset + at:a.data_offset + at + n] != out.map[b.data_offset + at:b.data_offset + at + n]:
                    raise Refused(f"verification failed: the tensor data differs near byte {at} of the data")


def rewrite(src: Opened, out_path: str, added: bytes, drop: Sequence[str], verify_data: str) -> tuple[str, dict[str, float]]:
    """Write the source with its keys changed to a temporary file beside out_path and verify it; returns the
    temporary file, which replace() then renames over out_path once the source is closed."""
    lay = src.layout
    meta = new_metadata(src, added, drop, len(HF_KEYS))
    n_data = lay.size - lay.data_offset if lay.n_tensors else 0
    pad = (-len(meta)) % lay.alignment if lay.n_tensors or lay.size > lay.infos_end else 0
    total = len(meta) + pad + n_data
    out_dir = os.path.dirname(os.path.abspath(out_path))
    free = shutil.disk_usage(out_dir).free
    if free < total + (64 << 20):
        raise Refused(f"{out_dir} has {free >> 20} MiB free; rewriting {os.path.basename(out_path)} needs {total >> 20} MiB "
                      "beside the original")
    fd, tmp = tempfile.mkstemp(prefix="." + os.path.basename(out_path) + ".", suffix=".embed-tmp", dir=out_dir)
    timing = {"bytes": float(total)}
    try:
        t0 = time.monotonic()
        with os.fdopen(fd, "wb", buffering=0) as f:
            f.write(meta)
            f.write(b"\0" * pad)
            _copy_range(src.path, f, lay.data_offset, n_data)
            f.flush()
            os.fsync(f.fileno())
        timing["write_s"] = time.monotonic() - t0
        if os.path.getsize(tmp) != total:
            raise Refused("the rewritten file has the wrong size")
        t0 = time.monotonic()
        verify_rewrite(src, tmp, drop, added, verify_data)
        timing["verify_s"] = time.monotonic() - t0
        shutil.copymode(src.path, tmp)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return tmp, timing


def replace(tmp: str, out_path: str) -> None:
    """The atomic step: the verified temporary file becomes out_path."""
    try:
        os.replace(tmp, out_path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    try:
        dir_fd = os.open(os.path.dirname(os.path.abspath(out_path)), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


# ---- the loader itself -----------------------------------------------------------------------------------------------

def find_llama_tokenize(arg: str | None) -> str | None:
    path = arg or os.environ.get("LLAMA_TOKENIZE") or shutil.which("llama-tokenize")
    if path and not (os.path.isfile(path) and os.access(path, os.X_OK)):
        raise Refused(f"{path} is not an executable llama-tokenize")
    return path


def loader_verdict(llama_tokenize: str, src: Opened, added: bytes = b"", drop: Sequence[str] = ()) -> dict[str, Any]:
    """Load the GGUF's metadata (with the keys changed, if given) in llama.cpp itself and return what it chose:
    {"backend": the "tokenizer backend = ..." text, "embedded": bool, "refusal": the reason the embedded file was not
    used, or None}. The probe file has no tensors and no split keys; the loader reads a vocab from it alone."""
    split = [kv.key for kv in src.layout.kvs if kv.key.startswith("split.")]
    meta = new_metadata(src, added, list(drop) + split, len(HF_KEYS) if added else 0, with_tensors=False)
    with tempfile.TemporaryDirectory(prefix="gguf-embed-") as tmp:
        probe = os.path.join(tmp, "probe.gguf")
        with open(probe, "wb") as f:
            f.write(meta)
        env = dict(os.environ)
        env.pop("ACI_TOKS", None)
        try:
            run = subprocess.run([llama_tokenize, "-m", probe, "-p", "Hello world", "--ids", "-v"],
                                 capture_output=True, text=True, errors="replace", timeout=600, env=env)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise Refused(f"cannot run {llama_tokenize}: {e}") from e
    log = run.stdout + run.stderr
    backends = re.findall(r"tokenizer backend\s*= (.*)", log)
    refusal = re.search(r"embedded tokenizer\.json not used \((.*)\)\s*$", log, re.M)
    if run.returncode != 0:
        raise Refused(f"{llama_tokenize} failed to load the metadata (exit {run.returncode}): {log.strip()[-400:]}")
    if not backends:
        raise Refused(f"{llama_tokenize} does not report a tokenizer backend: it is not a build that has the toks routes")
    backend = backends[0].strip()
    return {"backend": backend, "embedded": backend.startswith("toks ") and "embedded tokenizer.json" in backend,
            "refusal": refusal.group(1) if refusal else None}


# ---- the commands ----------------------------------------------------------------------------------------------------

def first_part(path: str) -> str:
    """The file that holds the metadata: path, or the first part of the split GGUF path belongs to."""
    with Opened(path) as g:
        count, no = g.get("split.count", 0), g.get("split.no", 0)
    if not count or count <= 1 or no == 0:
        return path
    m = SPLIT_NAME.match(os.path.basename(path))
    if not m:
        raise Refused(f"{path} is part {no + 1} of {count} of a split GGUF and its name does not say where part 1 is")
    first = os.path.join(os.path.dirname(path), f"{m['stem']}-00001-of-{m['count']}.gguf")
    if not os.path.isfile(first):
        raise Refused(f"{path} is part {no + 1} of {count}; the first part, which holds the metadata, is not at {first}")
    return first


def vocab_of(g: Opened) -> tuple[str, list[str], list[int] | None]:
    model = g.get(Keys.Tokenizer.MODEL)
    tokens = g.get(Keys.Tokenizer.LIST)
    types = g.get(Keys.Tokenizer.TOKEN_TYPE)
    if not isinstance(model, str) or not isinstance(tokens, list):
        raise Refused(f"{g.path} has no vocab (tokenizer.ggml.model and tokenizer.ggml.tokens)")
    if types is not None and len(types) != len(tokens):
        types = None
    return model, tokens, types


def fetch_model_dir(repo: str, revision: str, into: str) -> str:
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(repo, revision=revision, allow_patterns=TOKENIZER_FILES, local_dir=into)
    except Exception as e:
        raise Refused(f"cannot fetch {repo}@{revision}: {type(e).__name__}: {str(e)[:300]}") from e


def embed(args: argparse.Namespace) -> int:
    path = first_part(args.gguf[0])
    if path != args.gguf[0]:
        logger.info(f"{args.gguf[0]} is a later part of a split GGUF; the metadata is in {path}")
    out_path = args.out or path
    llama_tokenize = find_llama_tokenize(args.llama_tokenize)
    if llama_tokenize is None and not args.no_load_check:
        raise Refused("no llama-tokenize to prove that the loader accepts the file (give --llama-tokenize, set "
                      "LLAMA_TOKENIZE or put it on PATH), and --no-load-check was not given: toks refuses a "
                      "tokenizer.json it cannot reproduce, and only the loader can say whether it accepts this one")

    with Opened(path) as g, tempfile.TemporaryDirectory(prefix="gguf-embed-hf-") as tmp:
        model, tokens, types = vocab_of(g)
        split_count = g.get("split.count", 0) or 0
        if args.out and split_count > 1 and not SPLIT_NAME.match(os.path.basename(args.out)):
            raise Refused(f"{path} is part 1 of {split_count}: --out must keep the -00001-of-{split_count:05d}.gguf name, "
                          "and the other parts must be beside it")
        if model not in hf_tokenizer_json.SERVED_MODELS:
            raise Refused(f"tokenizer.ggml.model is {model!r}: llama.cpp does not serve that vocab type from an "
                          "embedded tokenizer.json")
        if types is None:
            raise Refused(f"{path} has no tokenizer.ggml.token_type for every token")

        model_dir = args.model_dir or fetch_model_dir(args.repo, args.revision, tmp)
        if not os.path.isdir(model_dir):
            raise Refused(f"{model_dir} is not a directory")
        try:
            chosen = hf_tokenizer_json.choose_embedding(model_dir)
        except hf_tokenizer_json.NotEmbedded as e:
            raise Refused(f"no tokenizer.json can be embedded with a guarantee: {e}") from e
        except ImportError as e:
            raise Refused(f"this needs Hugging Face tokenizers and transformers ({e})") from e
        refusal = hf_tokenizer_json.vocab_refusal(model, tokens, types, chosen.data) or \
            hf_tokenizer_json.canary_refusal(model, tokens, types, chosen.data, chosen.texts, chosen.ids)
        if refusal:
            raise Refused(f"the loader would not use the {chosen.origin} for this GGUF: {refusal}")

        added = encode_hf_keys(chosen.data, chosen.texts, chosen.ids, chosen.source)
        present = [key for key in HF_KEYS if key in g.layout.by_key]
        if present:
            current = b"".join(g.map[g.layout.by_key[k].start:g.layout.by_key[k].end] for k in present)
            same = len(present) == len(HF_KEYS) and current == added
            if same and out_path == path:
                logger.info(f"{path} already embeds this tokenizer.json with these canary ids; nothing to do")
                return 0
            if not same and not args.force:
                raise Refused(f"{path} already has {', '.join(present)} with other content; --force replaces them")

        if llama_tokenize:
            verdict = loader_verdict(llama_tokenize, g, added, HF_KEYS)
            if not verdict["embedded"]:
                reason = verdict["refusal"] or f"tokenizer backend = {verdict['backend']}"
                raise Refused(f"the loader does not choose the embedded file for this GGUF: {reason}")
            logger.info(f"loader check: tokenizer backend = {verdict['backend']}")
        else:
            logger.warning("--no-load-check: not proven that toks accepts this tokenizer.json; if it does not, the "
                           "loader says so and tokenizes this GGUF as before")

        lay = g.layout
        n_data = lay.size - lay.data_offset if lay.n_tensors else 0
        logger.info(f"embedding the {chosen.origin} ({len(chosen.data)} bytes, sha256 "
                    f"{hashlib.sha256(chosen.data).hexdigest()[:16]}) with {len(chosen.texts)} canary texts from "
                    f"{chosen.source}")
        if args.dry_run:
            logger.info(f"dry run: would rewrite {out_path} ({lay.size} bytes, {n_data} of them tensor data that only "
                        "moves)")
            return 0
        tmp_out, timing = rewrite(g, out_path, added, HF_KEYS, args.verify_data)
    replace(tmp_out, out_path)
    mib = timing["bytes"] / (1 << 20)
    logger.info(f"wrote {out_path}: {mib:.0f} MiB in {timing['write_s']:.2f} s ({mib / max(timing['write_s'], 1e-9):.0f} "
                f"MiB/s), verified ({args.verify_data}) in {timing['verify_s']:.2f} s"
                + (f"; parts 2 to {split_count} are unchanged" if split_count > 1 else ""))
    return 0


def check_one(path: str, llama_tokenize: str | None) -> dict[str, Any]:
    """What tokenizer backend the fork chooses for a GGUF, and why."""
    report: dict[str, Any] = {"file": path}
    first = first_part(path)
    if first != path:
        report["metadata_in"] = first
    with Opened(first) as g:
        model, tokens, types = vocab_of(g)
        report.update({
            "tokenizer.ggml.model": model, "tokenizer.ggml.pre": g.get(Keys.Tokenizer.PRE), "tokens": len(tokens),
            "vocab_type": hf_tokenizer_json.SERVED_MODELS.get(model, "not served through toks"),
            "split_parts": g.get("split.count", 0) or 1,
        })
        data = g.get(Keys.Tokenizer.HF_JSON)
        why: str | None = None
        if data is None:
            report["embedded_tokenizer_json"] = None
            why = "the GGUF has no tokenizer.huggingface.json"
        elif not isinstance(data, str):
            why = "tokenizer.huggingface.json is not a string"
        else:
            raw = data.encode("utf-8", "surrogateescape")
            texts, ids = g.get(Keys.Tokenizer.HF_CANARY_TEXTS), g.get(Keys.Tokenizer.HF_CANARY_IDS)
            report["embedded_tokenizer_json"] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                                                 "canary_texts": len(texts) if isinstance(texts, list) else 0,
                                                 "canary_source": g.get(Keys.Tokenizer.HF_CANARY_SOURCE)}
            why = hf_tokenizer_json.vocab_refusal(model, tokens, types, raw)
            if why is None and texts is None and ids is None:
                report["canary"] = "none recorded: the file is served only if toks agrees with the native tokenizer " \
                                   "on the probes, which the loader decides"
            elif why is None and types is not None:
                try:
                    why = hf_tokenizer_json.canary_refusal(model, tokens, types, raw, texts or [], ids or [])
                    report["canary"] = "hf tokenizers reproduces the recorded ids" if why is None else "fails"
                except ImportError:
                    report["canary"] = "not checked: hf tokenizers is not installed"
        report["embedded_route_refusal"] = why
        if why is None:
            report["predicted_backend"] = "toks, from the embedded tokenizer.json, if toks accepts the file"
        elif report["vocab_type"] == "BPE":
            report["predicted_backend"] = ("toks, rebuilt from the GGUF's metadata, if the fork lists this vocab for "
                                           f"tokenizer.ggml.pre {report['tokenizer.ggml.pre']!r}; else native")
        else:
            report["predicted_backend"] = "native"
        if llama_tokenize:
            verdict = loader_verdict(llama_tokenize, g)
            report["loader"] = verdict
            report["backend"] = verdict["backend"]
            report["reason"] = verdict["refusal"] or why or "the loader's own checks passed"
        else:
            report["backend"] = report["predicted_backend"] + " (predicted: no llama-tokenize to ask the loader)"
            report["reason"] = why or "the checks this tool can run without the loader passed"
    return report


def check(args: argparse.Namespace) -> int:
    llama_tokenize = find_llama_tokenize(args.llama_tokenize)
    status = 0
    reports = []
    for path in args.gguf:
        try:
            reports.append(check_one(path, llama_tokenize))
        except Refused as e:
            reports.append({"file": path, "error": str(e)})
            status = 1
    if args.json:
        print(json.dumps(reports, indent=1, ensure_ascii=False))
        return status
    for r in reports:
        print(r["file"])
        if "error" in r:
            print(f"  error: {r['error']}")
            continue
        if "metadata_in" in r:
            print(f"  metadata in: {r['metadata_in']} (part 1 of {r['split_parts']})")
        print(f"  vocab: tokenizer.ggml.model {r['tokenizer.ggml.model']!r} ({r['vocab_type']}), "
              f"pre {r['tokenizer.ggml.pre']!r}, {r['tokens']} tokens")
        emb = r.get("embedded_tokenizer_json")
        if emb:
            print(f"  embedded tokenizer.json: {emb['bytes']} bytes, sha256 {emb['sha256'][:16]}, "
                  f"{emb['canary_texts']} canary texts from {emb['canary_source']!r}")
        else:
            print("  embedded tokenizer.json: none")
        if "canary" in r:
            print(f"  canary: {r['canary']}")
        print(f"  backend: {r['backend']}")
        print(f"  why: {r['reason']}")
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("gguf", nargs="+", help="the GGUF (any part of a split one); several with --check")
    parser.add_argument("--check", action="store_true",
                        help="change nothing: report which tokenizer backend the fork chooses for each GGUF and why")
    parser.add_argument("--model-dir", help="the model's Hugging Face directory (tokenizer.json, tokenizer_config.json, ...)")
    parser.add_argument("--repo", help="the model's Hugging Face repo id; its tokenizer files are fetched at --revision")
    parser.add_argument("--revision", help="the commit of --repo to fetch")
    parser.add_argument("--out", help="write here instead of replacing the GGUF")
    parser.add_argument("--force", action="store_true", help="replace tokenizer.huggingface.* keys the GGUF already has")
    parser.add_argument("--dry-run", action="store_true", help="run every check and write nothing")
    parser.add_argument("--llama-tokenize", help="the fork's llama-tokenize, to ask the loader itself (default: "
                                                 "$LLAMA_TOKENIZE, then PATH)")
    parser.add_argument("--no-load-check", action="store_true",
                        help="write without a llama-tokenize to prove that the loader accepts the file")
    parser.add_argument("--verify-data", choices=("sample", "full", "size"), default="sample",
                        help="how the moved tensor data is compared with the original before the rename: 34 windows "
                             "(default), every byte, or its size only")
    parser.add_argument("--json", action="store_true", help="--check: print JSON")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    # this tool's own messages; the libraries it calls stay quiet unless --verbose
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, format="%(message)s")
    logger.setLevel(logging.DEBUG if args.verbose else logging.INFO)
    if not args.verbose:
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    try:
        if args.check:
            sys.exit(check(args))
        if len(args.gguf) != 1:
            parser.error("one GGUF at a time")
        if bool(args.model_dir) == bool(args.repo):
            parser.error("give the model with --model-dir, or with --repo and --revision")
        if args.repo and not args.revision:
            parser.error("--repo needs --revision: the tokenizer files of a commit, not of a moving branch")
        sys.exit(embed(args))
    except Refused as e:
        logger.error(f"refused, nothing was changed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
