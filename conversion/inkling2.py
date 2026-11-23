from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import TextModel, gguf


class Inkling2DSparkModel(TextModel):
    """Inkling2 DSpark draft (mtp.safetensors) as a DFLASH GGUF, export with --dspark"""
    model_arch = gguf.MODEL_ARCH.DFLASH

    _TARGET = {
        "model.llm.unembed.weight": "target.unembed",
        "model.language_model.unembed.weight": "target.unembed",
        "lm_head.weight": "target.unembed",
        "model.llm.embed_norm.weight": "target.embed_norm",
        "model.language_model.embed_norm.weight": "target.embed_norm",
        "model.language_model.embed_tokens.embed_norm.weight": "target.embed_norm",
    }

    _LAYER = {
        "self_attn.k_proj_ctx.weight": gguf.MODEL_TENSOR.DFLASH_ATTN_K_CTX,
        "self_attn.v_proj_ctx.weight": gguf.MODEL_TENSOR.DFLASH_ATTN_V_CTX,
        "self_attn.k_norm_ctx.weight": gguf.MODEL_TENSOR.DFLASH_ATTN_K_CTX_NORM,
        "dflare_norm.weight":          gguf.MODEL_TENSOR.DFLASH_CTX_NORM,
    }

    _ROOT = {
        "target.embed_norm":                  gguf.MODEL_TENSOR.TOKEN_EMBD_NORM,
        "mtp.norm.weight":                    gguf.MODEL_TENSOR.OUTPUT_NORM,
        "mtp.markov_head.markov_w1.weight":   gguf.MODEL_TENSOR.DSPARK_MARKOV_W1,
        "mtp.markov_head.rnn_proj.weight":    gguf.MODEL_TENSOR.DSPARK_JOINT_PROJ,
        "mtp.markov_head.rnn_proj.bias":      gguf.MODEL_TENSOR.DSPARK_JOINT_PROJ,
        "mtp.markov_head.dflare_norm.weight": gguf.MODEL_TENSOR.DSPARK_MARKOV_CTX_NORM,
    }

    _FOLD_ROWS = 4096

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hp = self.hparams
        mtp = hp.get("mtp_config")
        if not mtp:
            raise ValueError("Inkling2 DSpark export needs the mtp_config")
        if mtp.get("markov_head_type") != "rnn_hidden" or mtp.get("q_bias") or mtp.get("o_bias") or mtp["hidden_size"] != hp["hidden_size"]:
            raise ValueError(f"Inkling2 DSpark: unsupported mtp_config {mtp}")
        # ids count loop passes, the last id is the final norm output
        n_visits = self.block_count
        if (loop := hp.get("loop_config")) is not None:
            n_visits += (loop["num_passes"] - 1) * (loop["core_end"] - loop["core_start"])
        targets = mtp["target_layer_ids"]
        if len(targets) < 2 or targets != sorted(set(targets)) or targets[-1] != n_visits:
            raise ValueError(f"Inkling2 DSpark: target_layer_ids {targets} must be sorted and end at {n_visits}")
        self.mtp = mtp
        self.block_count = mtp["num_hidden_layers"]
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)

    @staticmethod
    def load_hparams(dir_model: Path, is_mistral_format: bool):
        # read config.json as is: AutoConfig does not know the inkling2 schema
        with open(dir_model / "config.json", encoding="utf-8") as f:
            return json.load(f)

    def index_tensors(self, remote_hf_model_id: str | None = None) -> dict[str, Callable[[], Tensor]]:
        if remote_hf_model_id is not None:
            raise NotImplementedError("Inkling2 DSpark export needs a local checkpoint")
        # mtp.safetensors is not in the weight map; the unembed and embed_norm come from the target
        tensors: dict[str, Callable[[], Tensor]] = {}
        with gguf.utility.SafetensorsLocal(self.dir_model / "mtp.safetensors") as part:
            for name in part.keys():
                if item := self.filter_tensors((name, lambda data=part[name]: self._eager_local(data))):
                    tensors[item[0]] = item[1]
        target = super().index_tensors(None)
        for name in ("target.unembed", "target.embed_norm"):
            if name not in target:
                raise ValueError(f"Inkling2 DSpark: the target checkpoint has no {name}")
            tensors[name] = target[name]
        return tensors

    @staticmethod
    def _eager_local(data: gguf.utility.LocalTensor) -> Tensor:
        from .base import LazyTorchTensor
        return LazyTorchTensor.from_local_tensor(data)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if name in cls._TARGET:
            return cls._TARGET[name], gen
        if name.startswith(("model.", "lm_head.")):
            return None
        if name.startswith("layers."):
            return f"model.{name}", gen
        return f"mtp.{name}", gen

    def dequant_model(self):
        super().dequant_model()
        from .base import LazyTorchTensor
        if "target.unembed" not in self.model_tensors:
            raise ValueError("Inkling2 DSpark: missing the target unembed")
        unembed = LazyTorchTensor.to_eager(self.model_tensors.pop("target.unembed")())
        weight = LazyTorchTensor.to_eager(self.model_tensors.pop("mtp.markov_head.hidden_out.weight")()).double()
        bias = LazyTorchTensor.to_eager(self.model_tensors.pop("mtp.markov_head.hidden_out.bias")()).double()
        n_embd = unembed.shape[1]
        if weight.shape[0] != n_embd or bias.shape != (n_embd,):
            raise ValueError(f"Inkling2 DSpark: hidden_out {tuple(weight.shape)} does not match unembed {tuple(unembed.shape)}")
        # markov_w2 = unembed @ hidden_out, in fp64 like vLLM, one row chunk at a time
        # padded tokens are never sampled, so keep only the tokenizer rows
        n_vocab = self.hparams["unpadded_vocab_size"]
        w2 = torch.empty((n_vocab, weight.shape[1]), dtype=torch.float32)
        w2_b = torch.empty((n_vocab,), dtype=torch.float32)
        for i in range(0, n_vocab, self._FOLD_ROWS):
            rows = unembed[i:min(i + self._FOLD_ROWS, n_vocab)].double()
            w2[i:i + rows.shape[0]] = (rows @ weight).float()
            w2_b[i:i + rows.shape[0]] = (rows @ bias).float()
        self.model_tensors["mtp.markov_head.fold.weight"] = lambda: w2
        self.model_tensors["mtp.markov_head.fold.bias"] = lambda: w2_b

    def prepare_metadata(self, vocab_only: bool):
        from_dir = self.fname_out.is_dir()
        super().prepare_metadata(vocab_only=vocab_only)
        if from_dir:
            self.fname_out = self.fname_out.parent / f"dspark-{self.fname_out.name}"

    def set_vocab(self):
        tokens, types, pre = self.get_vocab_base()
        n = self.hparams["unpadded_vocab_size"]
        self.gguf_writer.add_tokenizer_model("gpt2")
        self.gguf_writer.add_tokenizer_pre(pre)
        self.gguf_writer.add_token_list(tokens[:n])
        self.gguf_writer.add_token_types(types[:n])
        special = gguf.SpecialVocab(self.dir_model, load_merges=True)
        eos = self.hparams["eos_token_id"]
        special.special_token_ids["eos"] = eos
        special.special_token_ids["eot"] = eos
        special.add_special_token["bos"] = False
        special.add_to_gguf(self.gguf_writer)
        # the block uses mask_embd, the mask token id is not used
        self.gguf_writer.add_mask_token_id(0)

    def set_gguf_parameters(self):
        hp, mtp = self.hparams, self.mtp
        n = self.block_count
        w = self.gguf_writer
        w.add_block_count(n)
        w.add_context_length(mtp["max_position_embeddings"])
        w.add_embedding_length(mtp["hidden_size"])
        w.add_feed_forward_length(mtp["intermediate_size"])
        w.add_head_count(mtp["num_attention_heads"])
        w.add_head_count_kv(mtp["num_key_value_heads"])
        w.add_key_length(mtp["head_dim"])
        w.add_value_length(mtp["head_dim"])
        w.add_rope_dimension_count(mtp["head_dim"])
        w.add_rope_freq_base(float(mtp["rope_theta"]))
        w.add_layer_norm_rms_eps(mtp["rms_norm_eps"])
        # the block sees W positions before the anchor, llama.cpp SWA sees n_swa - 1
        w.add_sliding_window(mtp["sliding_window_size"] + 1)
        w.add_sliding_window_pattern([i in mtp["local_layer_ids"] for i in range(n)])
        w.add_final_logit_softcapping(hp["final_logit_softcapping"])
        w.add_block_size(mtp["block_size"])
        w.add_target_layers(mtp["target_layer_ids"])
        # slot 0 is the anchor, it does not predict a token
        w.add_sample_from_anchor(False)
        w.add_has_confidence_head(False)
        w.add_has_markov_context(True)
        w.add_file_type(self.ftype)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name in ("mtp.markov_head.fold.weight", "mtp.markov_head.fold.bias"):
            suffix = ".bias" if name.endswith(".bias") else ".weight"
            yield self.format_tensor_name(gguf.MODEL_TENSOR.DSPARK_MARKOV_W2, None, suffix), data_torch
            return
        if name == "mtp.markov_head.markov_w1.weight":
            data_torch = data_torch[:self.hparams["unpadded_vocab_size"]]
        if name in self._ROOT:
            suffix = ".bias" if name.endswith(".bias") else ".weight"
            yield self.format_tensor_name(self._ROOT[name], None, suffix), data_torch
            return
        if name == "mtp.fuse_weight":
            if tuple(data_torch.shape) != (self.block_count + 1, len(self.mtp["target_layer_ids"])):
                raise ValueError(f"Inkling2 DSpark: unexpected fuse_weight shape {tuple(data_torch.shape)}")
            # one row per draft layer, the last row is for the markov head
            alpha = torch.softmax(data_torch.float(), dim=-1)
            for i in range(self.block_count):
                yield self.format_tensor_name(gguf.MODEL_TENSOR.DFLASH_CTX_MIX, i), alpha[i]
            yield self.format_tensor_name(gguf.MODEL_TENSOR.DSPARK_MARKOV_CTX_MIX), alpha[-1]
            return
        if name == "mtp.mask_embed":
            # copy the one mask embedding to each mask slot
            yield self.format_tensor_name(gguf.MODEL_TENSOR.DSPARK_MASK_EMBD), data_torch.unsqueeze(0).expand(self.mtp["block_size"] - 1, -1).contiguous()
            return
        if name.startswith("mtp."):
            raise ValueError(f"Inkling2 DSpark: unexpected tensor {name!r}")
        assert bid is not None
        key = name.removeprefix(f"model.layers.{bid}.")
        if key in self._LAYER:
            yield self.format_tensor_name(self._LAYER[key], bid), data_torch
            return
        yield from super().modify_tensors(data_torch, name, bid)
