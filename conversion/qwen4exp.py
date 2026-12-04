from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import gguf
import numpy as np
import torch
from torch import Tensor

from .base import LazyTorchTensor, ModelBase
from .qwen import _LinearAttentionVReorderBase, _Qwen35MRopeMixin
from .qwen3vl import Qwen3VLVisionModel


@ModelBase.register("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM",
                    "Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM",
                    "Qwen4ForConditionalGeneration", "Qwen4ForCausalLM")
@ModelBase.example("unsloth/Qwen3.8-Flash-Next")
class Qwen4ExpTextModel(_Qwen35MRopeMixin, _LinearAttentionVReorderBase):
    """Qwen3.8-Flash-Next.

    Shares the Qwen3.5 gated delta net and interleaved mrope, and adds three things:
    hyper-connections in place of every layer norm, QSA sparse attention on the full
    attention layers, and PLE n-gram hash embeddings on a single layer.
    """

    model_arch = gguf.MODEL_ARCH.QWEN4EXP

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # shards held only until the row stride is known, normally none
        self._ple_pending: dict[int, Tensor] = {}
        self._ple_shard_rows: dict[int, int] = {}
        self._ple_row_dim: int | None = None
        self._ple_rows_per_shard: int | None = None
        self._ple_map: np.memmap | None = None
        self._ple_path: Path | None = None
        if self.ftype == gguf.LlamaFileType.MOSTLY_BF16:
            self._ple_storage_np_dtype = np.uint16
            self._ple_storage_torch_dtype = torch.bfloat16
        elif self.ftype == gguf.LlamaFileType.MOSTLY_F16:
            self._ple_storage_np_dtype = np.float16
            self._ple_storage_torch_dtype = torch.float16
        else:
            self._ple_storage_np_dtype = np.float32
            self._ple_storage_torch_dtype = torch.float32

    def set_vocab(self):
        # no tokenizer.json at the root: load the one in tokenizer-compat/
        compat = self.dir_model / "tokenizer-compat"
        if (self.dir_model / "tokenizer.json").is_file() or not (compat / "tokenizer.json").is_file():
            super().set_vocab()
            return
        dir_model = self.dir_model
        self.dir_model = compat
        try:
            super().set_vocab()
        finally:
            self.dir_model = dir_model

    def get_vocab_base_pre(self, tokenizer) -> str:
        res = super().get_vocab_base_pre(tokenizer)
        # Qwen4 hashes like Qwen3.5 but is tiktoken-encoded (ignore_merges)
        tokenizer_json = self.dir_model / "tokenizer.json"
        if res == "qwen35" and tokenizer_json.is_file():
            with open(tokenizer_json, encoding="utf-8") as f:
                if json.load(f).get("model", {}).get("ignore_merges"):
                    res = "qwen4"
        return res

    def _read_hash_constants(self, suffix: str) -> list[int]:
        """Read an int64 PLE constant straight from the checkpoint.

        prepare_tensors() casts every non-float dtype to float32 before
        modify_tensors() sees it (base.py), which would silently round these
        45-bit multipliers. Reading the lazy tensor here bypasses that.
        """
        for name, gen in self.model_tensors.items():
            if name.endswith(suffix):
                t = gen()
                if t.dtype != torch.int64:
                    t = t.to(torch.int64)
                return [int(x) for x in t.tolist()]
        raise ValueError(f"PLE constant {suffix!r} missing from the checkpoint")

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hp = self.hparams

        self.gguf_writer.add_hyper_connection_count(hp["hc_count"])
        self.gguf_writer.add_hyper_connection_low_rank(hp["hc_lowrank"])
        self.gguf_writer.add_embedding_length_out(hp["hc_count"] * hp["hidden_size"])

        if hp.get("output_gate_type") != "sigmoid":
            raise ValueError(
                f"unsupported output_gate_type {hp.get('output_gate_type')!r}; expected 'sigmoid'"
            )

        n_layer = hp["num_hidden_layers"]
        self.gguf_writer.add_indexer_head_count(hp["indexer_n_heads"])
        self.gguf_writer.add_indexer_key_length(hp["indexer_head_dim"])
        self.gguf_writer.add_indexer_top_k(hp["indexer_budget"])
        ratio = hp["indexer_compress_ratio"]
        layer_types = hp["layer_types"]
        self.gguf_writer.add_attention_compress_ratios(
            [0 if layer_types[i] == "linear_attention" else ratio for i in range(n_layer)]
            + [ratio] * (self.block_count - n_layer)
        )

        # ple_layer_ids is 1-based in the HF config; empty means no n-gram table,
        # so emit no PLE keys rather than optional ones
        ple_layers = [] if self.mtp_only else [i - 1 for i in hp.get("ple_layer_ids") or []]
        if not ple_layers:
            return
        self.gguf_writer.add_ple_layers(ple_layers)
        self.gguf_writer.add_ple_ngram_size(hp["ngram_size"])
        self.gguf_writer.add_ple_heads_per_ngram(hp["heads_per_ngram"])
        self.gguf_writer.add_ple_conv_kernel(hp["ple_conv_kernel_size"])
        self.gguf_writer.add_ple_eos_token_id(self._eos_token_id())
        # an image is decoded as an embeddings-only batch, so the graph has no placeholder
        # ids to hash; carry the id and let it stand in for those positions
        _img = self._image_token_id()
        if _img is not None:
            self.gguf_writer.add_ple_image_token_id(int(_img))
        n_ple_heads = (hp["ngram_size"] - 1) * hp["heads_per_ngram"]
        ple_embed_dim = hp.get("ple_embed_dim", hp["hidden_size"])
        if ple_embed_dim % n_ple_heads != 0:
            raise ValueError(
                f"ple_embed_dim {ple_embed_dim} is not divisible by {n_ple_heads} PLE heads"
            )
        self._ple_row_dim = ple_embed_dim // n_ple_heads
        self.gguf_writer.add_embedding_length_per_layer_input(self._ple_row_dim)

        self.gguf_writer.add_ple_layer_multipliers(
            self._read_hash_constants("ple_embedding.layer_multipliers")
        )
        self.gguf_writer.add_ple_head_offsets(
            self._read_hash_constants("ple_embedding.ngram_heads_offsets")
        )
        self.gguf_writer.add_ple_head_vocab_sizes(
            self._read_hash_constants("ple_embedding.ngram_heads_vocab_sizes")
        )

    def _image_token_id(self) -> int | None:
        # base.py merges text_config into the root of hparams, where image_token_id already is
        img = self.hparams.get("image_token_id")
        return None if img is None else int(img)

    def _eos_token_id(self) -> int:
        eos = self.hparams.get("eos_token_id")
        if isinstance(eos, list):
            # the PLE hash resets n-grams on the primary EOS
            return int(eos[-1])
        if eos is None:
            raise ValueError(
                "eos_token_id is required: the PLE hash resets its n-grams on it"
            )
        return int(eos)

    def modify_tensors(
        self, data_torch: Tensor, name: str, bid: int | None
    ) -> Iterable[tuple[str, Tensor]]:
        # int64 hash constants must stay exact; 1-D tensors force F32, so use KV
        if name.endswith("ple_embedding.layer_multipliers"):
            self._ple_multipliers = [int(x) for x in data_torch.tolist()]
            return []
        if name.endswith("ple_embedding.ngram_heads_offsets"):
            self._ple_head_offsets = [int(x) for x in data_torch.tolist()]
            return []
        if name.endswith("ple_embedding.ngram_heads_vocab_sizes"):
            self._ple_head_vocab_sizes = [int(x) for x in data_torch.tolist()]
            return []

        if ".ngram_embedding.shard_" in name:
            return self._place_ple_shard(data_torch, name)

        # one projection feeds indexer q and k; split it, as minimax-m3 does
        if ".indexer.index_qk_proj.weight" in name:
            n_q = self.hparams["indexer_n_heads"] * self.hparams["indexer_head_dim"]
            q = data_torch[:n_q]
            k = data_torch[n_q:]
            return [
                (
                    self.format_tensor_name(
                        gguf.MODEL_TENSOR.INDEXER_Q_PROJ, bid, ".weight"
                    ),
                    q,
                ),
                (
                    self.format_tensor_name(
                        gguf.MODEL_TENSOR.INDEXER_K_PROJ, bid, ".weight"
                    ),
                    k,
                ),
            ]

        # Gemma zero-centred gammas the inherited norm.weight rule misses
        if name.endswith(
            (
                ".ple.norm_key.weight",
                ".ple.norm_query.weight",
                ".ple.norm_conv.weight",
                ".indexer.q_layernorm.weight",
                ".indexer.k_layernorm.weight",
            )
        ):
            return [(self.map_tensor_name(name), data_torch + 1)]

        if name.endswith(".ple.conv1d.weight"):
            return [(self.map_tensor_name(name), data_torch.squeeze())]

        return super().modify_tensors(data_torch, name, bid)

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        yield from super().generate_extra_tensors()

        e_name = "mtp.fc_embedding.weight"
        h_name = "mtp.fc_hidden.weight"
        have_e = e_name in self.model_tensors
        have_h = h_name in self.model_tensors
        if not have_e and not have_h:
            return
        if not have_e or not have_h:
            raise KeyError(
                f"unpaired MTP input projection: need both {e_name} and {h_name}"
            )

        e = LazyTorchTensor.to_eager(self.model_tensors.pop(e_name)())
        h = LazyTorchTensor.to_eager(self.model_tensors.pop(h_name)())
        yield (
            self.format_tensor_name(
                gguf.MODEL_TENSOR.NEXTN_EH_PROJ,
                self.hparams["num_hidden_layers"],
            ),
            torch.cat([e, h], dim=1).contiguous(),
        )

    @classmethod
    def filter_tensors(cls, item):
        name, generator = item
        prefix = "mtp.hyper_connection_mixer."
        if name.startswith(prefix):
            if cls.no_mtp:
                return None
            assert cls._original_block_count is not None
            suffixes = {
                "hc_norm.weight": "hc_head_norm.weight",
                "input_mix_weight_down.weight": "hc_head_down.weight",
                "input_mix_weight_up.weight": "hc_head_up.weight",
            }
            suffix = name.removeprefix(prefix)
            if suffix not in suffixes:
                raise ValueError(
                    f"unsupported MTP hyper-connection mixer tensor {name!r}"
                )
            return (
                f"model.layers.{cls._original_block_count}.nextn.{suffixes[suffix]}",
                generator,
            )
        return super().filter_tensors(item)

    # -- the PLE table ----------------------------------------------------
    #
    # Stream the 128 shards to a memory map so only one is resident at a time.
    # BF16 uses raw uint16 storage because NumPy has no native BF16 dtype.

    def _place_ple_shard(
        self, data_torch: Tensor, name: str
    ) -> Iterable[tuple[str, Tensor]]:

        idx = int(name.rpartition(".shard_")[2].partition(".")[0])
        n_parts = self.hparams["split_ngram_parts"]
        rows, row_dim = int(data_torch.shape[0]), int(data_torch.shape[-1])

        if self._ple_row_dim is not None and row_dim != self._ple_row_dim:
            raise ValueError(
                f"PLE shard row width {row_dim} does not match metadata width {self._ple_row_dim}"
            )
        self._ple_row_dim = row_dim
        self._ple_shard_rows[idx] = rows

        if self._ple_map is None:
            if idx == n_parts - 1 and n_parts > 1:
                # the last shard can be short, so it cannot set the stride
                # this happens only if the checkpoint yields the shards out of order
                self._ple_pending[idx] = data_torch
                return []
            self._ple_rows_per_shard = rows
            self._ple_path = self.fname_out.parent / f".{self.fname_out.stem}.ple.tmp"
            self._ple_map = np.memmap(
                self._ple_path,
                dtype=self._ple_storage_np_dtype,
                mode="w+",
                shape=(n_parts * rows, row_dim),
            )

        for i, held in list(self._ple_pending.items()):
            self._ple_pending.pop(i)
            self._write_ple_shard(i, held)
        self._write_ple_shard(idx, data_torch)

        if len(self._ple_shard_rows) < n_parts:
            return []

        total = sum(self._ple_shard_rows.values())
        table = self._finish_ple_table(total)

        gguf_name = gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.PER_LAYER_TOKEN_EMBD]
        return [(gguf_name + ".weight", table)]

    def _write_ple_shard(self, idx: int, shard: Tensor) -> None:
        # the caller opens the map and fixes the stride before the first write
        assert self._ple_map is not None and self._ple_rows_per_shard is not None

        rows = int(shard.shape[0])
        if (
            idx != self.hparams["split_ngram_parts"] - 1
            and rows != self._ple_rows_per_shard
        ):
            raise ValueError(
                f"PLE shard {idx} has {rows} rows, expected {self._ple_rows_per_shard}; "
                "shards other than the last must be uniform for direct placement"
            )

        start = idx * self._ple_rows_per_shard
        # the shard is still lazy here; force it, so exactly one shard is resident
        from .base import LazyTorchTensor

        eager = (
            LazyTorchTensor.to_eager(shard)
            .to(self._ple_storage_torch_dtype)
            .contiguous()
        )
        if self._ple_storage_torch_dtype == torch.bfloat16:
            self._ple_map[start : start + rows] = eager.view(torch.uint16).numpy()
        else:
            self._ple_map[start : start + rows] = eager.numpy()
        del eager

    def _finish_ple_table(self, total_rows: int):
        # only reached once every shard has been written, so the map is open
        assert self._ple_map is not None and self._ple_path is not None
        assert self._ple_row_dim is not None

        self._ple_map.flush()
        del self._ple_map
        self._ple_map = None

        # trim the tail if the last shard came up short of a full stride
        itemsize = np.dtype(self._ple_storage_np_dtype).itemsize
        want = total_rows * self._ple_row_dim * itemsize
        if self._ple_path.stat().st_size != want:
            with open(self._ple_path, "r+b") as f:
                f.truncate(want)

        raw = np.memmap(
            self._ple_path,
            dtype=self._ple_storage_np_dtype,
            mode="r+",
            shape=(total_rows, self._ple_row_dim),
        )
        table = torch.from_numpy(np.asarray(raw))
        if self._ple_storage_torch_dtype == torch.bfloat16:
            table = table.view(torch.bfloat16)
        return table

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._ple_pending:
            raise ValueError(
                f"unprocessed PLE embedding shards: {sorted(self._ple_pending)}"
            )

    def write(self):
        try:
            super().write()
        finally:
            if self._ple_path is not None and self._ple_path.exists():
                self._ple_path.unlink()


@ModelBase.register("Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration", "Qwen4ForConditionalGeneration")
@ModelBase.example("unsloth/Qwen3.8-Flash-Next")
class Qwen4ExpVisionModel(Qwen3VLVisionModel):
    """The vision tower is an unmodified Qwen3-VL ViT."""
