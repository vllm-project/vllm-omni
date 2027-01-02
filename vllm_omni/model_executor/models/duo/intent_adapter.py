# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fail-closed fixed Intent adapter inventory and TP-local token replacement."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch.nn import functional as F

from vllm_omni.diffusion.models.duo.bundle import (
    DUO_1_0_INTENT_ADAPTER_SHA256,
    DUO_1_2_INTENT_ADAPTER_SHA256,
    parse_json_strict,
    sha256_file,
)
from vllm_omni.diffusion.models.duo.kernels import lora_epilogue, packed_lora_epilogue

TOKEN_KEY = "base_model.model.model.language_model.embed_tokens.token_adapter.trainable_tokens_delta"
_PROFILE_SHA = {"1.0": DUO_1_0_INTENT_ADAPTER_SHA256, "1.2": DUO_1_2_INTENT_ADAPTER_SHA256}
_TARGETS = frozenset("q_proj k_proj v_proj o_proj lm_head".split())
_FORBIDDEN_OPTS = (
    "use_dora use_rslora use_qalora lora_bias fan_in_fan_out layer_replication modules_to_save "
    "rank_pattern alpha_pattern target_parameters layers_to_transform layers_pattern exclude_modules "
    "alora_invocation_tokens ensure_weight_tying"
).split()


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


@dataclass(frozen=True)
class IntentAdapter:
    token_ids: tuple[int, ...]
    token_rows: torch.Tensor
    projections: dict[str, tuple[torch.Tensor, torch.Tensor]]
    scale: float
    effective_vocab_size: int
    config_sha256: str
    weights_sha256: str


def load_intent_adapter(
    directory: Path, text_config: dict, *, profile: str | None = None, expected_weights_sha256: str | None = None
) -> IntentAdapter:
    """Validate exact supported checkpoint contract, pin release digest, and consume every tensor."""
    root = Path(directory)
    cfg_path, w_path = root / "adapter_config.json", root / "adapter_model.safetensors"
    if profile is not None:
        _req(profile in _PROFILE_SHA, f"Unsupported Intent adapter profile: {profile!r}")
        pinned = _PROFILE_SHA[profile]
        _req(expected_weights_sha256 in (None, pinned), "Intent adapter expected digest disagrees with profile")
        expected_weights_sha256 = pinned
    w_sha = sha256_file(w_path)
    _req(expected_weights_sha256 in (None, w_sha), f"Intent adapter_model.safetensors SHA-256 mismatch: {w_sha}")

    cfg = parse_json_strict(cfg_path)
    _req(isinstance(cfg, dict), "Intent adapter_config.json must be a JSON object")
    assert isinstance(cfg, dict)
    ok_p = cfg.get("peft_type") == "LORA" and cfg.get("task_type") == "CAUSAL_LM" and cfg.get("bias") == "none"
    r, alpha = cfg.get("r"), cfg.get("lora_alpha")
    ok_r = type(r) is int and r == 8 and type(alpha) is int and alpha == 16
    _req(ok_p and ok_r and not any(cfg.get(k) for k in _FORBIDDEN_OPTS), "Unsupported PEFT config")
    _req(set(cfg.get("target_modules", ())) == _TARGETS, "Target modules mismatch")
    ids = cfg.get("trainable_token_indices")
    ok_ids = isinstance(ids, list) and bool(ids) and all(type(i) is int for i in ids) and len(set(ids)) == len(ids)
    _req(ok_ids, "Invalid trainable_token_indices")
    assert isinstance(ids, list)
    _req(0 <= min(ids) and max(ids) < text_config["vocab_size"], "Invalid trainable_token_indices")

    tok = parse_json_strict(root / "tokenizer.json")
    v_ids = set(tok["model"]["vocab"].values()) | {t["id"] for t in tok.get("added_tokens", ())}
    eff = max(v_ids) + 1
    _req(v_ids == set(range(eff)) and eff <= text_config["vocab_size"] and max(ids) < eff, "Bad vocab")

    h, hd = text_config["hidden_size"], text_config["head_dim"]
    qsz, kvsz = text_config["num_attention_heads"] * hd, text_config["num_key_value_heads"] * hd
    expected = {"lm_head": (h, eff)}
    for ly in range(text_config["num_hidden_layers"]):
        p = f"model.language_model.layers.{ly}.self_attn"
        expected |= {
            f"{p}.q_proj": (h, qsz),
            f"{p}.k_proj": (h, kvsz),
            f"{p}.v_proj": (h, kvsz),
            f"{p}.o_proj": (qsz, h),
        }
    keys = {TOKEN_KEY} | {f"base_model.model.{n}.lora_{s}.weight" for n in expected for s in ("A", "B")}
    projs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with safe_open(str(w_path), framework="pt", device="cpu") as src:
        _req(set(src.keys()) == keys, "Intent adapter tensor coverage mismatch")
        rows = src.get_tensor(TOKEN_KEY)
        _req(
            rows.shape == (len(ids), h) and rows.dtype == torch.float32 and bool(torch.isfinite(rows).all()), "Bad rows"
        )
        for n, (in_f, out_f) in expected.items():
            a = src.get_tensor(f"base_model.model.{n}.lora_A.weight")
            b = src.get_tensor(f"base_model.model.{n}.lora_B.weight")
            ok_t = a.shape == (8, in_f) and b.shape == (out_f, 8) and a.dtype == b.dtype == torch.float32
            _req(ok_t and bool(torch.isfinite(a).all() and torch.isfinite(b).all()), f"Invalid LoRA tensors for {n}")
            projs[n] = (a, b)
    return IntentAdapter(tuple(ids), rows, projs, 2.0, eff, sha256_file(cfg_path), w_sha)


def replace_local_token_rows(embedding: Any, token_ids: tuple[int, ...], rows: torch.Tensor) -> int:
    """Replace owned rows in a native VocabParallelEmbedding at load time."""
    w, sh = embedding.weight, embedding.shard_indices
    _req(rows.shape == (len(token_ids), w.shape[1]), "Trainable token replacement geometry mismatch")
    _req(all(0 <= i < embedding.num_embeddings for i in token_ids), "Trainable token exceeds vocab")
    lids, srows = [], []
    for sr, tid in enumerate(token_ids):
        if sh.org_vocab_start_index <= tid < sh.org_vocab_end_index:
            lids.append(tid - sh.org_vocab_start_index)
            srows.append(sr)
        elif sh.added_vocab_start_index <= tid < sh.added_vocab_end_index:
            lids.append(tid - sh.added_vocab_start_index + sh.num_org_elements_padded)
            srows.append(sr)
    if lids:
        with torch.no_grad():
            w.index_copy_(0, torch.tensor(lids, device=w.device), rows[srows].to(device=w.device, dtype=w.dtype))
    return len(lids)


class FixedFP32RowLoRA(torch.nn.Module):
    """Apply the FP32 LoRA delta after the native BF16 base reduction."""

    def __init__(self, base: Any, a: torch.Tensor, b: torch.Tensor, scale: float) -> None:
        super().__init__()
        self.base_layer, self.row_parallel, self.scale = base, base.tp_size > 1, scale
        exp_in = base.weight.shape[1] * (base.tp_size if self.row_parallel else 1)
        _req(a.shape[1] == exp_in and b.shape[0] == base.weight.shape[0], "Row LoRA geometry mismatch")
        if self.row_parallel:
            a = a.chunk(base.tp_size, 1)[base.tp_rank].contiguous()
        dev = base.weight.device
        self.register_buffer("lora_a", a.to(device=dev, dtype=torch.float32).clone())
        self.register_buffer("lora_b", b.to(device=dev, dtype=torch.float32).clone())

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    def forward(self, x: torch.Tensor):
        out = self.base_layer(x)
        base, extra = out if isinstance(out, tuple) else (out, None)
        low = F.linear(x.float(), self.lora_a)
        if self.row_parallel:
            from vllm.distributed import tensor_model_parallel_all_reduce

            low = tensor_model_parallel_all_reduce(low)
        merged = lora_epilogue(base, F.linear(low, self.lora_b), self.scale)
        return (merged, extra) if isinstance(out, tuple) else merged


class FixedFP32LoRAMethod:
    """Unquantized local projection preserving PEFT's cast/add order."""

    def __init__(self, base_method: Any, labels: tuple[str, ...], scale: float) -> None:
        self.base_method, self.labels, self.scale = base_method, labels, scale

    def __getattr__(self, name: str):
        return getattr(self.base_method, name)

    def apply(self, layer: Any, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        base, val = self.base_method.apply(layer, x, bias), x.float()
        ds = tuple(
            F.linear(F.linear(val, getattr(layer, f"duplex_lora_{k}_a")), getattr(layer, f"duplex_lora_{k}_b"))
            for k in self.labels
        )
        return lora_epilogue(base, ds[0], self.scale) if len(ds) == 1 else packed_lora_epilogue(base, ds, self.scale)


def shard_intent_lora(layer: Any, label: str, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return TP-owned FP32 factors without merging weights."""
    if label in ("q", "k", "v"):
        rep = 1 if label == "q" else layer.num_kv_head_replicas
        hd = layer.v_head_size if label == "v" else layer.head_size
        w = layer.num_heads * layer.head_size if label == "q" else layer.num_kv_heads * hd
        b = b.narrow(0, (layer.tp_rank // rep) * w, w)
    elif label == "head":
        sh, local = layer.shard_indices, b.new_zeros((layer.weight.shape[0], b.shape[1]))
        for s, e, o in (
            (sh.org_vocab_start_index, sh.org_vocab_end_index, 0),
            (sh.added_vocab_start_index, sh.added_vocab_end_index, sh.num_org_elements_padded),
        ):
            if e > s:
                local[o : o + e - s] = b[s:e]
        b = local
    else:
        raise ValueError(f"Unknown Intent LoRA projection {label}")
    return a.contiguous(), b.contiguous()


def install_fixed_intent_adapter(model: Any, adapter: IntentAdapter, *, experimental_tp: bool = False) -> dict:
    """Preflight and activate a single audited adapter after native base weight loading."""
    decoder, emb = model.language_model.model, model.language_model.model.embed_tokens
    _req(emb.tp_size == 1 or experimental_tp, "Fixed FP32 Intent adapter TP>1 is not yet validated")
    _req(emb.num_embeddings == adapter.effective_vocab_size, "Intent vocab must match adapter tokenizer")
    _req(getattr(model, "duplex_adapter_manifest", None) is None, "Fixed Intent adapter already installed")
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    targets, row_targets = [], []
    for idx, ly in enumerate(decoder.layers):
        p = f"model.language_model.layers.{idx}.self_attn"
        targets.append(
            (ly.self_attn.qkv_proj, tuple((k, adapter.projections[f"{p}.{k}_proj"]) for k in ("q", "k", "v")))
        )
        row_targets.append((ly.self_attn, adapter.projections[f"{p}.o_proj"]))
    targets.append((model.language_model.lm_head, (("head", adapter.projections["lm_head"]),)))
    sharded = [(ly, tuple((k, shard_intent_lora(ly, k, a, b)) for k, (a, b) in fs)) for ly, fs in targets]
    unq = (UnquantizedLinearMethod, UnquantizedEmbeddingMethod)
    for ly, fs in sharded:
        _req(isinstance(ly.quant_method, unq) and ly.weight.dtype == torch.bfloat16, "Requires unquantized BF16")
        ok_g = sum(b.shape[0] for _, (_, b) in fs) == ly.weight.shape[0]
        _req(ok_g and all(a.shape[1] == ly.weight.shape[1] for _, (a, _) in fs), "Projection geometry mismatch")
    row_wraps = []
    for attn, (a, b) in row_targets:
        _req(attn.o_proj.weight.dtype == torch.bfloat16, "Requires BF16 row projections")
        row_wraps.append((attn, FixedFP32RowLoRA(attn.o_proj, a, b, adapter.scale)))

    count = replace_local_token_rows(emb, adapter.token_ids, adapter.token_rows)
    for ly, fs in sharded:
        for k, (a, b) in fs:
            ly.register_buffer(f"duplex_lora_{k}_a", a.to(device=ly.weight.device, dtype=torch.float32))
            ly.register_buffer(f"duplex_lora_{k}_b", b.to(device=ly.weight.device, dtype=torch.float32))
        ly.quant_method = FixedFP32LoRAMethod(ly.quant_method, tuple(k for k, _ in fs), adapter.scale)
    for attn, wrap in row_wraps:
        attn.o_proj = wrap
    model.duplex_adapter_manifest = {
        "weights_sha256": adapter.weights_sha256,
        "config_sha256": adapter.config_sha256,
        "effective_vocab_size": adapter.effective_vocab_size,
        "token_rows_replaced": count,
        "projection_count": len(adapter.projections),
        "tp_size": emb.tp_size,
        "lora_dtype": "float32",
        "merged": False,
    }
    return model.duplex_adapter_manifest
