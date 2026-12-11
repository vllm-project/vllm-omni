# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Looped Qwen3.5-2B Stage 0 AR model for ACE Music V1 Flash.

Maps the 24 physical Qwen3.5-2B layers into ``16 + 8 * depth`` logical visits
(default ``depth=2`` -> 32 logical layers: 8 prelude + 8 recurrent core x 2 +
8 coda) while keeping vLLM's native compiled ``Qwen3_5Model`` backbone,
per-visit KV/GDN cache slots, CUDA graph capture, and DSpark speculative
decoding fully intact.

Boundary injection is applied via forward pre-hooks on the first layer of each
core visit (``layers[8]``, ``layers[16]``, ...). LinearBase modules are shared
directly across repeated core visits so quantized checkpoints (MXFP8, FP8,
INT8, INT4) repack each weight tensor exactly once in
``process_weights_after_loading``.
"""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import regex as re
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration

from .constants import (
    BASE_LAYER_TYPES,
    DEFAULT_LOOP_DEPTH,
    EOS_TOKEN_ID,
    LOOP_CODA_LAYERS,
    LOOP_CORE,
    LOOP_CORE_LAYERS,
    LOOP_PHYSICAL_LAYERS,
    LOOP_PRELUDE_LAYERS,
    SUPPORTED_LOOP_DEPTHS,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
    from vllm.v1.worker.gpu.model_states.interface import ModelState
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)

ARCHITECTURE = "AceMusicFlashARForConditionalGeneration"
_LAYER_WEIGHT_RE = re.compile(r"^(model\.language_model\.layers\.)(\d+)(\..+)$")


def logical_layers(depth: int = DEFAULT_LOOP_DEPTH) -> tuple[int, ...]:
    """Return physical layer indices for each logical visit at ``depth``."""
    if depth not in SUPPORTED_LOOP_DEPTHS:
        raise ValueError(f"Unsupported ACE Music loop depth {depth}; expected one of {SUPPORTED_LOOP_DEPTHS}")
    return (
        *range(LOOP_PRELUDE_LAYERS),
        *(LOOP_CORE * depth),
        *range(LOOP_PRELUDE_LAYERS + LOOP_CORE_LAYERS, LOOP_PHYSICAL_LAYERS),
    )


def expanded_layer_types(
    base_layer_types: Iterable[str] = BASE_LAYER_TYPES,
    *,
    depth: int = DEFAULT_LOOP_DEPTH,
) -> list[str]:
    """Expand 24 physical Qwen3.5 layer types into ``16 + 8 * depth`` logical entries."""
    types = tuple(base_layer_types)
    if len(types) != LOOP_PHYSICAL_LAYERS:
        raise ValueError(f"Expected {LOOP_PHYSICAL_LAYERS} physical layer types, got {len(types)}")
    return [types[idx] for idx in logical_layers(depth)]


def build_hf_overrides(
    *,
    depth: int = DEFAULT_LOOP_DEPTH,
    injection_path: str | None = None,
) -> dict[str, Any]:
    """Return a static ``hf_overrides`` dict suitable for YAML or programmatic launch."""
    overrides: dict[str, Any] = {
        "architectures": [ARCHITECTURE],
        "text_config": {
            "num_hidden_layers": LOOP_PRELUDE_LAYERS + LOOP_CODA_LAYERS + LOOP_CORE_LAYERS * depth,
            "layer_types": expanded_layer_types(depth=depth),
        },
    }
    if injection_path is not None:
        overrides["ace_loop_injection_path"] = str(injection_path)
    return overrides


def configure_loop(
    config: Any,
    *,
    depth: int = DEFAULT_LOOP_DEPTH,
    injection_path: str | None = None,
) -> Any:
    """Expand a HF Qwen3.5 config in-place for programmatic ``hf_overrides`` callables."""
    if not hasattr(config, "text_config"):
        return config
    text = config.text_config
    if text.num_hidden_layers != LOOP_PHYSICAL_LAYERS or len(text.layer_types) != LOOP_PHYSICAL_LAYERS:
        raise ValueError(
            f"ACE Music loop expansion requires the 24-layer Qwen3.5-2B config, "
            f"got num_hidden_layers={text.num_hidden_layers} len(layer_types)={len(text.layer_types)}"
        )
    layout = logical_layers(depth)
    types = tuple(text.layer_types)
    text.layer_types = [types[layer] for layer in layout]
    text.num_hidden_layers = len(layout)
    config.architectures = [ARCHITECTURE]
    if injection_path is not None:
        config.ace_loop_injection_path = str(injection_path)
    return config


def read_ortho_epsilon(loop_dir: Path) -> float | None:
    """Read orthogonal injection epsilon from ``loop/config.json`` (None -> additive)."""
    config_path = loop_dir / "config.json"
    if not config_path.is_file():
        return None
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("injection") != "orthoinj":
        return None
    epsilon = float(config["ortho_eps"])
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError(f"Expected positive finite ortho_eps in {config_path}, got {epsilon!r}")
    return epsilon


def inject_loop_boundary(
    state: torch.Tensor,
    decay: torch.Tensor,
    write: torch.Tensor,
    epsilon: float | None,
) -> torch.Tensor:
    """Apply additive or orthogonal loop-boundary state injection.

    For orthogonal injection (``epsilon is not None``), remove the component of
    ``state * decay`` along ``write`` in float32 before adding ``write``.
    """
    retained = state * decay
    if epsilon is not None:
        value = retained.float()
        anchor = write.float()
        denom = anchor.square().sum(dim=-1, keepdim=True) + epsilon
        coeff = (value * anchor).sum(dim=-1, keepdim=True) / denom
        retained = (value - coeff * anchor).to(retained.dtype)
    return retained + write


def _build_model_state_cls() -> type[ModelState]:
    """Return an OmniMambaHybridModelState subclass that tracks exact per-slot request stages.

    Bound directly to each engine's model instance (zero module-level mutable state):
      * ``add_request`` records whether every admitted request (including ``plan`` with
        ``window=0``) is in the ``music`` stage.
      * ``remove_request`` clears finished or preempted slots immediately.
      * ``prepare_inputs`` evaluates ``slot_is_music[idx_mapping_np[:num_reqs]].all()``
        for the exact requests scheduled in the *current* step, before ``forward()``,
        ``compute_logits()``, and ``speculator.propose()`` execute.
      * ``prepare_dummy_inputs`` unconditionally resets the flag to ``False``.
    """
    from vllm_omni.worker_v2.model_states.omni_mamba_hybrid import OmniMambaHybridModelState

    class AceMusicFlashModelState(OmniMambaHybridModelState):
        def __init__(
            self,
            vllm_config: VllmConfig,
            model: torch.nn.Module,
            encoder_cache: EncoderCache | None,
            device: torch.device,
        ) -> None:
            super().__init__(vllm_config, model, encoder_cache, device)
            self._slot_is_music = np.zeros(self.max_num_reqs, dtype=np.bool_)
            self._req_id_to_slot: dict[str, int] = {}
            model._ace_slot_is_music = self._slot_is_music
            model._ace_current_step_all_music = False

        def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
            super().add_request(req_index, new_req_data)
            extra = getattr(new_req_data.sampling_params, "extra_args", None) or {}
            self._req_id_to_slot[new_req_data.req_id] = req_index
            self._slot_is_music[req_index] = extra.get("ace_stage") == "music"

        def remove_request(self, req_id: str) -> None:
            super().remove_request(req_id)
            slot = self._req_id_to_slot.pop(req_id, None)
            if slot is not None:
                self._slot_is_music[slot] = False

        def prepare_inputs(self, input_batch: InputBatch, req_states: RequestState) -> dict[str, Any]:
            num_reqs = int(input_batch.num_reqs)
            if num_reqs > 0:
                self.model._ace_current_step_all_music = bool(
                    self._slot_is_music[input_batch.idx_mapping_np[:num_reqs]].all()
                )
            else:
                self.model._ace_current_step_all_music = False
            return super().prepare_inputs(input_batch, req_states)

        def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
            self.model._ace_current_step_all_music = False
            return super().prepare_dummy_inputs(num_reqs, num_tokens)

    return AceMusicFlashModelState


_MODEL_STATE_CLS: type[ModelState] | None = None


def _get_ace_model_state_cls() -> type[ModelState]:
    global _MODEL_STATE_CLS
    if _MODEL_STATE_CLS is None:
        _MODEL_STATE_CLS = _build_model_state_cls()
    return _MODEL_STATE_CLS


def _can_enable_dspark_music_tail(speculator: Any) -> tuple[bool, str]:
    """Check whether a DSparkSpeculator instance satisfies lossless music-tail invariants."""
    from vllm.distributed.parallel_state import get_tp_group

    if get_tp_group().world_size != 1:
        return False, "TP > 1"
    if getattr(speculator, "_sharded_sequential_comm", None) is not None:
        return False, "batch-sharded sequential sampling active"
    if getattr(speculator, "_draft_topk", None) is not None:
        return False, "dspark_draft_topk active"
    if getattr(speculator, "_d2t_scatter_index", None) is not None:
        return False, "reduced draft vocab (d2t) active"
    if getattr(speculator, "draft_watermarker", None) is not None:
        return False, "draft watermarker active"
    if getattr(speculator, "acceptance_estimator", None) is not None:
        return False, "online acceptance estimator active"
    model = getattr(speculator, "model", None)
    if model is None:
        return False, "draft model missing"
    if hasattr(model, "apply_output_logit_transform") or hasattr(model, "sample_sequential"):
        return False, "custom draft output transform / sample_sequential"
    lm_head = getattr(model, "lm_head", None)
    lm_w = getattr(lm_head, "weight", None) if lm_head is not None else None
    if lm_w is None or lm_w.ndim != 2:
        return False, "lm_head.weight unavailable"
    logits_proc = getattr(model, "logits_processor", None)
    if getattr(logits_proc, "soft_cap", None) is not None:
        return False, "logits soft_cap active"
    org_vocab = int(getattr(logits_proc, "org_vocab_size", lm_w.shape[0]))
    if org_vocab <= EOS_TOKEN_ID or int(lm_w.shape[0]) < org_vocab:
        return False, f"vocab too small (org_vocab={org_vocab}, rows={lm_w.shape[0]})"
    inner = getattr(model, "model", None)
    markov_head = getattr(inner, "markov_head", None) if inner is not None else None
    markov_w2 = getattr(markov_head, "markov_w2", None) if markov_head is not None else None
    mw2_w = getattr(markov_w2, "weight", None) if markov_w2 is not None else None
    if mw2_w is None or mw2_w.ndim != 2 or int(mw2_w.shape[0]) < org_vocab:
        return False, "markov_w2.weight unavailable or too small"
    if getattr(markov_w2, "is_w4a16_nvfp4", False):
        return False, "nvfp4 markov_w2"
    draft_logits = getattr(speculator, "draft_logits", None)
    if draft_logits is not None:
        if draft_logits.values.dtype != lm_w.dtype or int(draft_logits.values.shape[-1]) < org_vocab:
            return False, "draft_logits dtype/vocab mismatch"
    return True, "ok"


def _sample_sequential_dspark_music_tail(
    speculator: Any,
    num_reqs: int,
    head_hidden: torch.Tensor,
) -> None:
    """100% lossless BF16 music-tail sequential sampling for DSpark.

    Restricts the draft ``lm_head`` projection, all ``K`` sequential ``markov_w2``
    projections, and ``gumbel_sample`` / ``greedy_argmax`` to the contiguous
    control+music tail ``[EOS_TOKEN_ID:org_vocab]`` (32,801 rows instead of 280,845),
    scattering cached draft logits directly into ``draft_logits.values[:, :, S:V]``.
    """
    from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    model = speculator.model
    org_vocab: int = speculator._ace_music_tail_org_vocab
    scale: float = speculator._ace_music_tail_logit_scale
    tail_lm_w: torch.Tensor = model.lm_head.weight[EOS_TOKEN_ID:org_vocab]
    tail_markov_w2: torch.Tensor = model.model.markov_head.markov_w2.weight[EOS_TOKEN_ID:org_vocab]

    n_spec = speculator.num_speculative_steps
    num_sample = num_reqs * n_spec
    sample_hidden = head_hidden[speculator.sample_indices[:num_sample]]

    tail_base = F.linear(sample_hidden, tail_lm_w)
    if scale != 1.0:
        tail_base = tail_base * scale
    tail_vocab = tail_base.shape[-1]
    tail_base = tail_base.view(num_reqs, n_spec, tail_vocab)

    prev = speculator.input_buffers.input_ids[speculator._anchor_idx[:num_reqs]]
    idx_map = speculator.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
    sample_pos = speculator.sample_pos[:num_sample].view(num_reqs, n_spec)
    out_tokens = speculator.draft_tokens[:num_reqs]
    hidden_by_step = sample_hidden.view(num_reqs, n_spec, -1)

    draft_logits = speculator.draft_logits
    tail_logits_cache = draft_logits.values[:, :, EOS_TOKEN_ID:org_vocab] if draft_logits is not None else None
    row_mapping = draft_logits.row_mapping if draft_logits is not None else None

    markov_embeds: list[torch.Tensor] = []
    state: torch.Tensor | None = None
    for i in range(n_spec):
        markov_embed, state = speculator._markov_step(prev, hidden_by_step[:, i], state)
        if speculator.use_confidence_head:
            markov_embeds.append(markov_embed)
        tail_bias = F.linear(markov_embed, tail_markov_w2)
        if scale != 1.0:
            tail_bias = tail_bias * scale
        logits_i = tail_base[:, i]
        if tail_logits_cache is None:
            draft_sampled_i = greedy_argmax(logits_i + tail_bias) + EOS_TOKEN_ID
        else:
            bias_arg: torch.Tensor | None = tail_bias
            if not speculator._fuse_markov_bias or tail_bias.dtype != logits_i.dtype:
                logits_i = logits_i + tail_bias
                bias_arg = None
            draft_sampled_i = (
                gumbel_sample(
                    logits_i,
                    idx_map[:, i],
                    speculator.temperature,
                    speculator.seeds,
                    sample_pos[:, i] - 1,
                    apply_temperature=True,
                    is_drafting=True,
                    logits_cache=tail_logits_cache,
                    logits_cache_col=speculator._step_cols[i],
                    use_fp64=speculator.use_fp64_gumbel,
                    logits_cache_row_mapping=row_mapping,
                    bias=bias_arg,
                )
                + EOS_TOKEN_ID
            )
        out_tokens[:, i] = draft_sampled_i
        prev = draft_sampled_i

    if speculator.use_confidence_head:
        confidence = model.compute_confidence(sample_hidden, torch.stack(markov_embeds, dim=1).flatten(0, 1)).view(
            num_reqs, n_spec
        )
        speculator.draft_token_confidence_probs[:num_reqs] = confidence


def _install_dspark_music_tail_patch() -> None:
    """Install an idempotent dual-CUDA-graph lossless music-tail path on DSparkSpeculator.

    Activates ONLY for speculator instances loaded against an
    ``AceMusicFlashARForConditionalGeneration`` target with the flag set, leaving
    all other models and the shared vLLM installation untouched.
    """
    try:
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.attention.backends.utils import PAD_SLOT_ID
        from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
        from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
    except ImportError:
        return

    if getattr(DSparkSpeculator, "_ace_music_tail_patched", False):
        return

    orig_load_model = DSparkSpeculator.load_model
    orig_capture = DSparkSpeculator.capture
    orig_sample_sequential = DSparkSpeculator._sample_sequential
    orig_propose = DSparkSpeculator.propose

    propose_params = list(inspect.signature(orig_propose).parameters.keys())
    # Positional indices inside `*args` (after `self` and `input_batch`).
    dummy_run_arg_idx = propose_params.index("dummy_run") - 2 if "dummy_run" in propose_params else None
    is_profile_arg_idx = propose_params.index("is_profile") - 2 if "is_profile" in propose_params else None

    def _patched_load_model(self: Any, target_model: torch.nn.Module) -> None:
        orig_load_model(self, target_model)
        self._ace_music_tail_enabled = False
        self._ace_music_tail_active = False
        self._ace_music_tail_cg_manager = None
        self._ace_music_tail_prefix_clean = False
        self._ace_target_model = target_model
        if not getattr(target_model, "_ace_music_tail_drafter_enabled", False):
            return
        ok, reason = _can_enable_dspark_music_tail(self)
        if not ok:
            logger.info("ACE Music DSpark music-tail drafter disabled: %s", reason)
            return
        logits_proc = self.model.logits_processor
        self._ace_music_tail_org_vocab = int(getattr(logits_proc, "org_vocab_size", self.model.lm_head.weight.shape[0]))
        self._ace_music_tail_logit_scale = float(getattr(logits_proc, "scale", 1.0))
        self._ace_music_tail_enabled = True
        logger.info(
            "Enabled 100%% lossless BF16 Music-Tail DSpark drafter (rows %d..%d = %d / %d, "
            "lm_head + %dx markov_w2 + tail gumbel_sample)",
            EOS_TOKEN_ID,
            self._ace_music_tail_org_vocab,
            self._ace_music_tail_org_vocab - EOS_TOKEN_ID,
            self._ace_music_tail_org_vocab,
            self.num_speculative_steps,
        )

    def _patched_capture(self: Any) -> None:
        self._ace_music_tail_active = False
        orig_capture(self)
        if not getattr(self, "_ace_music_tail_enabled", False):
            return
        cg_mgr = getattr(self, "query_cudagraph_manager", None)
        if cg_mgr is None or cg_mgr.cudagraph_mode == CUDAGraphMode.NONE:
            return
        tail_cg_mgr = DFlashCudaGraphManager(
            self.vllm_config,
            self.device,
            cg_mgr.cudagraph_mode,
            decode_query_lens={self.num_query_per_req: self.max_num_reqs},
        )
        self.sample_indices.zero_()
        self.sample_pos.zero_()
        self.sample_idx_mapping.fill_(-1)
        self._context_slot_mappings.fill_(PAD_SLOT_ID)
        self._ace_music_tail_active = True
        try:
            tail_cg_mgr.capture(
                self._generate_draft,
                self.input_buffers,
                self.block_tables,
                self.attn_groups,
                self.kv_cache_config,
                self.max_model_len,
                causal=self._group_causal,
                prepare_forward=self._prepare_graph_forward,
                progress_bar_desc="Capturing dspark music-tail CUDA graphs",
            )
        finally:
            self._ace_music_tail_active = False
            self._ace_music_tail_prefix_clean = False
        self._ace_music_tail_cg_manager = tail_cg_mgr

        orig_run_fullgraph = cg_mgr.run_fullgraph

        def _dispatch_run_fullgraph(batch_desc: Any) -> Any:
            if self._ace_music_tail_active and self._ace_music_tail_cg_manager is not None:
                return self._ace_music_tail_cg_manager.run_fullgraph(batch_desc)
            return orig_run_fullgraph(batch_desc)

        cg_mgr.run_fullgraph = _dispatch_run_fullgraph

    def _patched_sample_sequential(self: Any, num_reqs: int, head_hidden: torch.Tensor) -> None:
        if getattr(self, "_ace_music_tail_active", False):
            _sample_sequential_dspark_music_tail(self, num_reqs, head_hidden)
            return
        orig_sample_sequential(self, num_reqs, head_hidden)

    def _patched_propose(self: Any, input_batch: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        if not getattr(self, "_ace_music_tail_enabled", False):
            return orig_propose(self, input_batch, *args, **kwargs)
        dummy_run = bool(
            kwargs["dummy_run"]
            if "dummy_run" in kwargs
            else (args[dummy_run_arg_idx] if dummy_run_arg_idx is not None and len(args) > dummy_run_arg_idx else False)
        )
        is_profile = bool(
            kwargs["is_profile"]
            if "is_profile" in kwargs
            else (
                args[is_profile_arg_idx] if is_profile_arg_idx is not None and len(args) > is_profile_arg_idx else False
            )
        )
        num_reqs = int(input_batch.num_reqs)
        idx_np = getattr(input_batch, "idx_mapping_np", None)
        slot_is_music = getattr(self._ace_target_model, "_ace_slot_is_music", None)
        use_tail = (
            not dummy_run
            and not is_profile
            and num_reqs > 0
            and idx_np is not None
            and slot_is_music is not None
            and bool(slot_is_music[idx_np[:num_reqs]].all())
        )
        if use_tail:
            if self.draft_logits is not None and not self._ace_music_tail_prefix_clean:
                vals = self.draft_logits.values
                vals[:, :, :EOS_TOKEN_ID].fill_(float("-inf"))
                org_vocab = self._ace_music_tail_org_vocab
                if vals.shape[-1] > org_vocab:
                    vals[:, :, org_vocab:].fill_(float("-inf"))
                self._ace_music_tail_prefix_clean = True
            self._ace_music_tail_active = True
        else:
            self._ace_music_tail_active = False
            self._ace_music_tail_prefix_clean = False
        try:
            return orig_propose(self, input_batch, *args, **kwargs)
        finally:
            self._ace_music_tail_active = False

    DSparkSpeculator.load_model = _patched_load_model
    DSparkSpeculator.capture = _patched_capture
    DSparkSpeculator._sample_sequential = _patched_sample_sequential
    DSparkSpeculator.propose = _patched_propose
    DSparkSpeculator._ace_music_tail_patched = True


def _resolve_injection_path(vllm_config: VllmConfig) -> Path:
    """Locate ``loop/weights.safetensors`` from hf_config override or model directory."""
    hf_config = vllm_config.model_config.hf_config
    explicit = getattr(hf_config, "ace_loop_injection_path", None)
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"Configured ace_loop_injection_path does not exist: {path}")
        return path
    searched: list[str] = []
    for base in (vllm_config.model_config.model, getattr(hf_config, "_name_or_path", None)):
        if not base:
            continue
        candidate = Path(str(base)) / "loop" / "weights.safetensors"
        searched.append(str(candidate))
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Required ACE Music loop injection weights not found; searched: {', '.join(searched) or '<none>'}"
    )


class AceMusicFlashARForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """Looped Qwen3.5-2B Stage 0 AR model for ACE Music V1 Flash.

    Preserves vLLM's native compiled ``Qwen3_5Model`` forward path so CUDA graph
    capture (``FULL_DECODE_ONLY``), prefix caching (``mamba_cache_mode="align"``),
    quantized kernels (MXFP8/FP8/INT8/INT4), and DSpark speculative decoding work
    out of the box.
    """

    # Hybrid GDN + full attention uses multiple KV cache groups; Stage 0 -> Stage 1
    # only transfers generated token IDs, so disable omni single-group hidden caching.
    requires_full_prefix_cached_hidden_states = False
    uses_native_kv_cache_only = True

    @classmethod
    def get_model_state_cls(cls) -> type[ModelState]:
        return _get_ace_model_state_cls()

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)

        decoder = self.language_model.model
        num_logical = decoder.config.num_hidden_layers
        core_visits = num_logical - (LOOP_PRELUDE_LAYERS + LOOP_CODA_LAYERS)
        if core_visits <= 0 or core_visits % LOOP_CORE_LAYERS != 0:
            raise ValueError(
                f"Expected logical num_hidden_layers = 16 + 8 * depth (depth in {SUPPORTED_LOOP_DEPTHS}), "
                f"got {num_logical}. Ensure hf_overrides expands text_config.num_hidden_layers and layer_types."
            )
        self.depth = core_visits // LOOP_CORE_LAYERS
        self.layout = logical_layers(self.depth)
        self.first_occurrence = {layer: self.layout.index(layer) for layer in range(LOOP_PHYSICAL_LAYERS)}

        layers = decoder.layers
        if len(layers) != len(self.layout):
            raise ValueError(
                f"AceMusicFlashARForConditionalGeneration expects all {len(self.layout)} logical layers "
                f"in this pipeline stage, got {len(layers)}"
            )

        # Share parameters and LinearBase modules across repeated core visits so
        # quantized weights (MXFP8/FP8/Marlin INT4/INT8) are repacked exactly once.
        for index, physical in enumerate(self.layout):
            canonical = self.first_occurrence[physical]
            if index == canonical:
                continue
            source_params = dict(layers[canonical].named_parameters())
            target_layer = layers[index]
            for name, value in source_params.items():
                module_name, _, parameter_name = name.rpartition(".")
                target_layer.get_submodule(module_name).register_parameter(parameter_name, value)
            for name, module in list(layers[canonical].named_modules()):
                if isinstance(module, LinearBase):
                    target_layer.set_submodule(name, module)

        # Determine compute dtype/device from model_config + embedding table
        # (never from quantized linear weights whose dtype may be fp8/int32).
        embed_param = decoder.embed_tokens.weight
        device = embed_param.device
        dtype = vllm_config.model_config.dtype
        width = decoder.config.hidden_size

        injection_path = _resolve_injection_path(vllm_config)
        self.ortho_eps = read_ortho_epsilon(injection_path.parent)

        # Initial loop state table: load explicit table if shipped, otherwise
        # construct the checkpoint's deterministic seed-42 table.
        initial_state: torch.Tensor | None = None
        table_path = injection_path.parent / "initial_state.safetensors"
        if table_path.is_file():
            initial_state = load_file(str(table_path))["initial_state"].to(device=device, dtype=dtype)
        if initial_state is None:
            generator = torch.Generator(device=device).manual_seed(42)
            initial_state = torch.randn(
                vllm_config.model_config.max_model_len,
                width,
                dtype=dtype,
                device=device,
                generator=generator,
            ) / math.sqrt(width)
        self.register_buffer("initial_state", initial_state, persistent=False)

        weights = load_file(str(injection_path))
        expected_keys = {"projection.weight", "log_a", "dt_bias"}
        if set(weights) != expected_keys:
            raise ValueError(
                f"Unexpected ACE loop injection keys in {injection_path}: {sorted(weights)} != {sorted(expected_keys)}"
            )
        proj_w = weights["projection.weight"]
        log_a = weights["log_a"]
        dt_bias = weights["dt_bias"]
        if proj_w.shape != (width, width) or log_a.shape != (width,) or dt_bias.shape != (width,):
            raise ValueError(
                f"Loop injection tensor shapes do not match hidden_size={width}: "
                f"proj={tuple(proj_w.shape)}, log_a={tuple(log_a.shape)}, dt_bias={tuple(dt_bias.shape)}"
            )
        if not all(torch.isfinite(t).all() for t in weights.values()):
            raise ValueError(f"Non-finite values in loop injection weights: {injection_path}")
        step = F.softplus(dt_bias.float())
        scale = step.to(device=device, dtype=dtype)
        decay = torch.exp(-step * log_a.float().exp()).to(device=device, dtype=dtype)
        projection = proj_w.to(device=device, dtype=dtype)
        logger.info(
            "Loaded ACE Music loop injection weights from %s (depth=%d, ortho_eps=%s)",
            injection_path,
            self.depth,
            self.ortho_eps,
        )

        # Fold injection_scale into projection rows (bit-exact: linear(x, W) * s == linear(x, W * s[:, None]))
        # and pre-multiply initial_state by injection_decay to eliminate redundant elementwise kernels per step.
        scaled_projection = (projection.float() * scale.float()[:, None]).to(device=device, dtype=dtype)
        decayed_initial_state = (initial_state.float() * decay.float()).to(device=device, dtype=dtype)

        self.register_buffer("injection_projection", scaled_projection, persistent=False)
        self.register_buffer("injection_scale", scale, persistent=False)
        self.register_buffer("injection_decay", decay, persistent=False)
        self.register_buffer("decayed_initial_state", decayed_initial_state, persistent=False)
        self._loop_write: torch.Tensor | None = None
        self._loop_anchor_f32: torch.Tensor | None = None
        self._loop_denom_f32: torch.Tensor | None = None

        # Per-instance deterministic stage flags populated by AceMusicFlashModelState.
        # Default False guarantees full-vocab fallback outside ModelRunner V2.
        self._ace_slot_is_music: np.ndarray | None = None
        self._ace_current_step_all_music: bool = False
        self._tp_world_size: int | None = None
        self._ace_music_tail_drafter_enabled: bool = True
        if getattr(vllm_config, "speculative_config", None) is not None:
            _install_dspark_music_tail_patch()

        # Register dynamo/CUDA-graph-compatible pre-hooks at each core visit boundary.
        layers[LOOP_CORE[0]].register_forward_pre_hook(self._inject_first_visit, with_kwargs=True)
        for visit in range(1, self.depth):
            hook = self._reinject_final_visit if visit == self.depth - 1 else self._reinject_later_visit
            layers[LOOP_CORE[0] + visit * LOOP_CORE_LAYERS].register_forward_pre_hook(hook, with_kwargs=True)

    def _apply_ortho_or_add(
        self,
        retained: torch.Tensor,
        write: torch.Tensor,
        anchor_f32: torch.Tensor | None,
        denom_f32: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.ortho_eps is not None and anchor_f32 is not None and denom_f32 is not None:
            value = retained.float()
            coeff = (value * anchor_f32).sum(dim=-1, keepdim=True) / denom_f32
            retained = (value - coeff * anchor_f32).to(retained.dtype)
        return retained + write

    def _inject_first_visit(
        self,
        _layer: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """First core visit: compute projected write and initialize from pre-decayed position table."""
        if args:
            positions, hidden, residual = args[0], args[1], args[2]
            token_positions = positions[0] if positions.ndim == 2 else positions
            summed = hidden if residual is None else (hidden + residual)
            write = F.linear(summed, self.injection_projection)
            self._loop_write = write
            if self.ortho_eps is not None:
                anchor = write.float()
                denom = anchor.square().sum(dim=-1, keepdim=True) + self.ortho_eps
                self._loop_anchor_f32 = anchor
                self._loop_denom_f32 = denom
            injected = self._apply_ortho_or_add(
                self.decayed_initial_state[token_positions], write, self._loop_anchor_f32, self._loop_denom_f32
            )
            return (positions, injected, None, *args[3:]), kwargs

        hidden = kwargs["hidden_states"]
        residual = kwargs["residual"]
        positions = kwargs["positions"]
        token_positions = positions[0] if positions.ndim == 2 else positions
        summed = hidden if residual is None else (hidden + residual)
        write = F.linear(summed, self.injection_projection)
        self._loop_write = write
        if self.ortho_eps is not None:
            anchor = write.float()
            denom = anchor.square().sum(dim=-1, keepdim=True) + self.ortho_eps
            self._loop_anchor_f32 = anchor
            self._loop_denom_f32 = denom
        kwargs["hidden_states"] = self._apply_ortho_or_add(
            self.decayed_initial_state[token_positions], write, self._loop_anchor_f32, self._loop_denom_f32
        )
        kwargs["residual"] = None
        return args, kwargs

    def _clear_loop_state(self) -> None:
        """Release cached per-step loop boundary activations so large prefills do not linger in VRAM."""
        self._loop_write = None
        self._loop_anchor_f32 = None
        self._loop_denom_f32 = None

    def _reinject_later_visit(
        self,
        _layer: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Subsequent core visits: decay previous visit output and re-inject cached write."""
        if args:
            positions, hidden, residual = args[0], args[1], args[2]
            state = hidden if residual is None else (hidden + residual)
            injected = self._apply_ortho_or_add(
                state * self.injection_decay, self._loop_write, self._loop_anchor_f32, self._loop_denom_f32
            )
            return (positions, injected, None, *args[3:]), kwargs

        hidden = kwargs["hidden_states"]
        residual = kwargs["residual"]
        state = hidden if residual is None else (hidden + residual)
        kwargs["hidden_states"] = self._apply_ortho_or_add(
            state * self.injection_decay, self._loop_write, self._loop_anchor_f32, self._loop_denom_f32
        )
        kwargs["residual"] = None
        return args, kwargs

    def _reinject_final_visit(
        self,
        layer: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Final core visit: re-inject cached write and immediately drop activation references."""
        try:
            return self._reinject_later_visit(layer, args, kwargs)
        finally:
            self._clear_loop_state()

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        # 100% mathematically lossless BF16 music-tail lm_head slicing:
        # Activates only when TP=1 and AceMusicFlashModelState verified every request
        # scheduled in the *current* step is in the "music" stage.
        if self._ace_current_step_all_music:
            if self._tp_world_size is None:
                from vllm.distributed import get_tensor_model_parallel_world_size

                self._tp_world_size = get_tensor_model_parallel_world_size()
            if self._tp_world_size == 1:
                lm_head = getattr(self.language_model, "lm_head", None)
                weight = getattr(lm_head, "weight", None) if lm_head is not None else None
                if weight is not None and weight.ndim == 2 and int(weight.shape[0]) > EOS_TOKEN_ID:
                    org_vocab = int(getattr(lm_head, "org_vocab_size", weight.shape[0]))
                    tail_logits = F.linear(hidden_states, weight[EOS_TOKEN_ID:org_vocab])
                    logits = tail_logits.new_full((*hidden_states.shape[:-1], org_vocab), float("-inf"))
                    logits[..., EOS_TOKEN_ID:] = tail_logits
                    return logits
        return super().compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the 24 physical layers once and remap coda layers to logical indices."""

        def _remap() -> Iterable[tuple[str, torch.Tensor]]:
            for name, value in weights:
                match = _LAYER_WEIGHT_RE.match(name)
                if match is not None:
                    head, index_str, tail = match.groups()
                    name = f"{head}{self.first_occurrence[int(index_str)]}{tail}"
                yield name, value

        return super().load_weights(_remap())

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return Qwen3_5ForConditionalGeneration.forward(self, *args, **kwargs)
        finally:
            self._clear_loop_state()


__all__ = [
    "ARCHITECTURE",
    "AceMusicFlashARForConditionalGeneration",
    "build_hf_overrides",
    "configure_loop",
    "expanded_layer_types",
    "inject_loop_boundary",
    "logical_layers",
    "read_ortho_epsilon",
]
