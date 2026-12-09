# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import gc
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from itertools import islice
from typing import Any

import torch
from torch import nn
from transformers import Qwen2Config, Qwen3VLProcessor
from transformers.models.qwen2_5_vl.processing_qwen2_5_vl import Qwen2_5_VLProcessor
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.config import CacheConfig, CUDAGraphMode, VllmConfig, get_current_vllm_config
from vllm.distributed import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.interfaces import SupportsMultiModal, SupportsPP
from vllm.model_executor.models.qwen2 import Qwen2DecoderLayer, Qwen2MLP
from vllm.model_executor.models.qwen2_5_vl import (
    Qwen2_5_VLDummyInputsBuilder,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLMultiModalProcessor,
    Qwen2_5_VLProcessingInfo,
)
from vllm.model_executor.models.qwen2_vl import Qwen2VLMultiModalDataParser
from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer, Qwen3MLP
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    StageMissingLayer,
    WeightsMapper,
    init_vllm_registered_model,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.config import (
    patch_rope_parameters,
    set_default_rope_theta,
)

from vllm_omni.model_executor.models.mammoth_moda2.moe_cudagraph import (
    MoERoutingKey,
    get_moe_routing_key,
)
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.model_executor.models.utils import add_prefix_to_loaded_weights, is_interleaved
from vllm_omni.transformers_utils.configs.mammoth_moda2 import Mammothmoda2Config

logger = init_logger(__name__)


def _runtime_meta(runtime_info: dict[str, Any]) -> dict[str, Any]:
    """Accept both legacy flat metadata and the canonical nested payload."""
    meta = runtime_info.get("meta")
    return meta if isinstance(meta, dict) else runtime_info


def _is_t2i(meta: dict[str, Any]) -> bool:
    task = meta.get("omni_task")
    return isinstance(task, list) and bool(task) and task[0] == "t2i"


def _enable_moe_routing_cudagraph_specialize(vllm_config: VllmConfig) -> None:
    """Turn on mask-keyed FULL MoE graphs when the stage uses FULL capture (#9865).

    Auto-enables for any cudagraph mode that includes FULL. An in-process
    ``object.__setattr__(..., False)`` before model load is still honored as
    an opt-out for tests / tooling; ``CompilationConfig`` forbids this key in
    deploy YAML / ``--compilation-config`` JSON, so user-facing remediation is
    a cudagraph mode without FULL.
    """
    compilation_config = getattr(vllm_config, "compilation_config", None)
    if compilation_config is None:
        return
    cg_mode = getattr(compilation_config, "cudagraph_mode", None)
    if cg_mode is None or not cg_mode.has_mode(CUDAGraphMode.FULL):
        return
    if hasattr(compilation_config, "cudagraph_specialize_moe_routing") and (
        compilation_config.cudagraph_specialize_moe_routing is False
    ):
        return
    object.__setattr__(compilation_config, "cudagraph_specialize_moe_routing", True)


def _first_int(value: Any) -> int:
    if isinstance(value, (list, tuple)):
        value = value[0]
    return int(value)


def moe_enable(moe_type, layer_type, layer_idx) -> bool:
    """Determine if MoE should be enabled for a specific layer type and index.

    Args:
        moe_type (str): The MoE configuration string (e.g., "ffn", "ffn_attention-14:28").
        layer_type (str): The type of layer being checked (e.g., "ffn", "attention").
        layer_idx (int): The index of the current layer.

    Returns:
        bool: True if MoE should be enabled for this layer, False otherwise.
    """
    if ":" in moe_type:
        # moe_type like ffn_attention-14:28
        moe_type, layers = moe_type.split("-")
        start, end = [int(n) for n in layers.split(":")]
    else:
        start, end = 0, float("inf")
    assert moe_type in ["none", "attention", "ffn", "ffn_attention"]
    return layer_type in moe_type and start <= layer_idx < end


TokenRouting = tuple[torch.Tensor, torch.Tensor]


def _build_token_routing(gen_token_mask: torch.Tensor | None) -> TokenRouting | None:
    """Build eager generation/base positions partitioning the Boolean mask.

    Consumers trust tuples from this builder for the same token batch. Positions
    must be disjoint, complete, in range, and agree with any supplied mask or
    token IDs. Cardinality checks do not validate arbitrary external tuples.
    During capture, return None so callers retain the graph-safe mask path
    without constructing data-dependent position tensors.
    """
    if gen_token_mask is None or _is_graph_capturing(gen_token_mask.device):
        return None
    flat_mask = gen_token_mask.reshape(-1)
    return torch.where(flat_mask)[0], torch.where(~flat_mask)[0]


_WARNED_CAPTURE_PROBES: set[str] = set()


def _warn_missing_capture_probe_once(dev_type: str) -> None:
    """Report a missing capture probe once per backend instead of failing silently.

    A backend whose graph capture is exposed under a different name would
    otherwise always report "not capturing", sending both call sites down the
    eager path and baking host-side routing into the recorded graph.
    """
    if dev_type in _WARNED_CAPTURE_PROBES:
        return
    _WARNED_CAPTURE_PROBES.add(dev_type)
    logger.warning(
        "torch.%s exposes no is_current_stream_capturing(); MoE routing cannot "
        "detect graph capture on this backend and will use eager dispatch.",
        dev_type,
    )


def _is_graph_capturing(device: torch.device) -> bool:
    """Return True when the current stream on `device` is capturing a device graph.

    CUDA/XPU/NPU graph capture bakes host-side control flow (`.any()`/`.all()`,
    `.item()`) into the recorded graph. During capture the dummy inputs are all
    zeros, so a branch taken on those values would replay the wrong path for
    real inputs. Callers switch to a graph-safe `torch.where` path here instead.
    """
    dev_type = device.type
    if dev_type == "cuda":
        if not torch.cuda.is_available():
            return False
        return bool(torch.cuda.is_current_stream_capturing())
    if dev_type == "npu":
        is_capturing = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        if not callable(is_capturing):
            _warn_missing_capture_probe_once(dev_type)
            return False
        return bool(is_capturing())
    if dev_type == "xpu":
        is_capturing = getattr(getattr(torch, "xpu", None), "is_current_stream_capturing", None)
        if not callable(is_capturing):
            _warn_missing_capture_probe_once(dev_type)
            return False
        return bool(is_capturing())
    return False


def _moe_blend(
    hidden_states: torch.Tensor,
    und_expert: Callable[[torch.Tensor], torch.Tensor],
    gen_expert: Callable[[torch.Tensor], torch.Tensor],
    gen_token_mask: torch.Tensor,
) -> torch.Tensor:
    """Graph-safe MoE routing: run both experts and select per token via `torch.where`.

    Unlike the eager path, this never reads the mask on the host and emits no
    data-dependent control flow, so the emitted kernels can be captured into a
    device graph and replayed with any mask value.
    """
    if hidden_states.ndim == 3:
        b, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        flat_hid = hidden_states.reshape(-1, hidden_states.shape[-1])
    elif hidden_states.ndim == 2:
        flat_hid = hidden_states
    else:
        raise ValueError(f"Unexpected hidden_states shape: {tuple(hidden_states.shape)}")

    if gen_token_mask.numel() != flat_hid.shape[0]:
        raise ValueError(
            "gen_token_mask shape mismatch: "
            f"mask={tuple(gen_token_mask.shape)}, hidden_states={tuple(hidden_states.shape)}"
        )

    und_out = und_expert(flat_hid)
    gen_out = gen_expert(flat_hid)
    # bool mask [total_tokens, 1] broadcasts against [total_tokens, D_out].
    sel = gen_token_mask.reshape(-1).unsqueeze(-1)
    merged = torch.where(sel, gen_out, und_out)
    if hidden_states.ndim == 3:
        return merged.view(b, seq_len, merged.shape[-1])
    return merged


def make_empty_intermediate_tensors_with_gen_mask(
    batch_size: int,
    hidden_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> IntermediateTensors:
    """Empty PP intermediate tensors, including a seeded ``gen_token_mask``.

    Rank > 0 always needs the key during capture/replay; the first rank
    overwrites it with the real mask derived from ``input_ids`` when
    ``requires_raw_input_tokens`` holds.
    """
    return IntermediateTensors(
        {
            "hidden_states": torch.zeros((batch_size, hidden_size), dtype=dtype, device=device),
            "residual": torch.zeros((batch_size, hidden_size), dtype=dtype, device=device),
            "gen_token_mask": torch.zeros((batch_size,), dtype=torch.bool, device=device),
        }
    )


def moe_forward(
    hidden_states: torch.Tensor,
    und_expert: Callable[[torch.Tensor], torch.Tensor],
    gen_expert: Callable[[torch.Tensor], torch.Tensor] | None,
    gen_token_mask: torch.Tensor | None = None,
    *,
    token_routing: TokenRouting | None = None,
) -> torch.Tensor:
    """Perform Mixture-of-Experts (MoE) routing and forward pass.

    This function routes tokens to either the understanding expert (`und_expert`) or the
    generation expert (`gen_expert`) based on the `gen_token_mask`.

    Routing Logic:
    - If `gen_expert` is None: All tokens go to `und_expert`.
    - During graph capture, require the mask and use graph-safe blending.
    - If no routing tuple is provided, derive it from `gen_token_mask`.
    - If routing is absent or has no generation positions: All tokens go to `und_expert`.
    - If routing has no understanding positions: All tokens go to `gen_expert`.
    - Otherwise (mixed batch):
        - Tokens where `gen_token_mask` is True go to `gen_expert`.
        - Tokens where `gen_token_mask` is False go to `und_expert`.
        - Results are written back to their original token positions.

    Args:
        hidden_states (torch.Tensor): Input hidden states. Shape: `(batch_size, seq_len, hidden_size)`
            or `(num_tokens, hidden_size)`.
        und_expert (Callable): The expert module for understanding/text tokens.
            Takes `(N, D)` tensor, returns `(N, D_out)`.
        gen_expert (Callable | None): The expert module for generation/image tokens, or None.
            If provided, takes `(N, D)` tensor, returns `(N, D_out)`.
        gen_token_mask (torch.Tensor | None): Boolean mask indicating generation tokens.
            Shape matches `hidden_states` (excluding feature dim). True for generation tokens.
        token_routing (TokenRouting | None): Trusted generation and understanding
            positions from `_build_token_routing` for this token batch. Takes
            precedence over the mask in eager execution and avoids rebuilding
            routing in each decoder layer; arbitrary external tuples are not
            validated. Capture uses the mask instead of this tuple.

    Returns:
        torch.Tensor: The processed hidden states with the same shape as input (except potentially
        different feature dimension if `D_out != D`).
    """
    if gen_expert is None:
        return und_expert(hidden_states)

    # Capture path: specialty selects which experts are recorded (#9865).
    # Default specialty is BLEND (#9764 dual-expert + torch.where). ALL_UND /
    # ALL_GEN graphs record a single expert; host dispatch picks the graph
    # via MoERoutingKey before replay (outside the captured region).
    if _is_graph_capturing(hidden_states.device):
        if gen_token_mask is None or gen_token_mask.numel() == 0:
            raise RuntimeError(
                "MammothModa2 MoE CUDA-graph capture requires gen_token_mask; "
                "keep input_ids on the mm graph path via requires_raw_input_tokens. "
                "If capture still fails (for example on a PP path that drops the mask), "
                "set enforce_eager: true. "
                "PIECEWISE is not a workaround: MoE still hits this path whenever "
                "the current stream is capturing."
            )
        specialty = get_moe_routing_key()
        if specialty is MoERoutingKey.ALL_UND:
            return und_expert(hidden_states)
        if specialty is MoERoutingKey.ALL_GEN:
            return gen_expert(hidden_states)
        return _moe_blend(hidden_states, und_expert, gen_expert, gen_token_mask)

    if token_routing is None:
        token_routing = _build_token_routing(gen_token_mask)
    if token_routing is None:
        return und_expert(hidden_states)

    if hidden_states.ndim == 2:
        flat_hid = hidden_states
        d_model = hidden_states.shape[-1]
        total_tokens = hidden_states.shape[0]
    elif hidden_states.ndim == 3:
        d_model = hidden_states.shape[-1]
        flat_hid = hidden_states.reshape(-1, d_model)  # (B*L, D)
        total_tokens = flat_hid.shape[0]
    else:
        raise ValueError(f"Unexpected hidden_states shape: {tuple(hidden_states.shape)}")

    # Validate before reshape to catch shape mismatches where numel() would
    # coincidentally match after flattening dimensions of different sizes.
    if gen_token_mask is not None and gen_token_mask.numel() != total_tokens:
        raise ValueError(
            "gen_token_mask shape mismatch: "
            f"mask={tuple(gen_token_mask.shape)}, hidden_states={tuple(hidden_states.shape)}"
        )

    gen_pos, und_pos = token_routing
    if gen_pos.numel() + und_pos.numel() != total_tokens:
        raise ValueError(
            "token_routing size mismatch: "
            f"routing={gen_pos.numel() + und_pos.numel()}, hidden_states={tuple(hidden_states.shape)}"
        )
    if gen_pos.numel() == 0:
        return und_expert(hidden_states)
    if und_pos.numel() == 0:
        return gen_expert(hidden_states)

    gen_pos = gen_pos.to(device=flat_hid.device)
    und_pos = und_pos.to(device=flat_hid.device)
    gen_hid = flat_hid.index_select(0, gen_pos)
    und_hid = flat_hid.index_select(0, und_pos)

    # 1.1 Generation tokens (True)
    gen_out = gen_expert(gen_hid)  # (N_gen, D)

    # 1.2 Understanding tokens (False)
    und_out = und_expert(und_hid)  # (N_und, D)
    out_dim = und_out.shape[-1]
    output_dtype = torch.promote_types(gen_out.dtype, und_out.dtype)

    merged = torch.empty(
        (total_tokens, out_dim),
        dtype=output_dtype,
        device=und_out.device,
    )
    merged.index_copy_(0, gen_pos, gen_out.to(dtype=output_dtype))
    merged.index_copy_(0, und_pos, und_out.to(dtype=output_dtype))

    if hidden_states.ndim == 2:
        return merged.view(total_tokens, out_dim).contiguous()
    return merged.view(*hidden_states.shape[:-1], out_dim).contiguous()


class Mammothmoda2Processor(Qwen2_5_VLProcessor):
    """Qwen2.5-VL Processor with MammothU tokenizer."""

    tokenizer_class = ("MammothUTokenizer", None)


class MammothModa2ARProcessingInfo(Qwen2_5_VLProcessingInfo):
    """Processes multi-modal information for MammothModa2 AR, returning the VL sub-configuration."""

    def get_hf_config(self):
        mammoth_cfg: Mammothmoda2Config = self.ctx.get_hf_config(Mammothmoda2Config)
        llm_cfg = getattr(mammoth_cfg, "llm_config", None)
        return llm_cfg

    def get_hf_processor(self, **kwargs: object) -> Mammothmoda2Processor:
        return self.ctx.get_hf_processor(
            Mammothmoda2Processor,
            use_fast=kwargs.pop("use_fast", True),
            **kwargs,
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        # MammothModa2 currently supports only image input, not video.
        return {"image": None}

    def get_data_parser(self) -> Qwen2VLMultiModalDataParser:
        # vLLM >=0.16 expects the parser to be provided by ProcessingInfo,
        # not by BaseMultiModalProcessor._get_data_parser.
        return Qwen2VLMultiModalDataParser(
            spatial_merge_size=self.get_hf_config().vision_config.spatial_merge_size,
            expected_hidden_size=self._get_expected_hidden_size(),
        )


class MammothModa2ARDummyInputsBuilder(Qwen2_5_VLDummyInputsBuilder):
    """Reuse Qwen2.5-VL's dummy input generation logic."""


class MammothModa2ARMultiModalProcessor(Qwen2_5_VLMultiModalProcessor):
    """Reuse Qwen2.5-VL's multi-modal processing,"""


class Mammoth2DecoderLayer(Qwen2DecoderLayer):
    def __init__(
        self,
        config: Qwen2Config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        # Must patch rope parameters on config BEFORE calling super().__init__,
        # because Qwen2DecoderLayer.__init__ creates Qwen2Attention using the
        # config's rope settings.  Patching afterwards would leave the attention
        # module initialised with wrong parameters, causing shape mismatches in
        # rotary_embedding at runtime.
        patch_rope_parameters(config)
        set_default_rope_theta(config, default_theta=1000000)
        super().__init__(config, cache_config, quant_config, prefix)

        self.moe_enable = moe_enable(config.moe_type, "ffn", layer_idx)
        if self.moe_enable:
            self.gen_mlp = Qwen2MLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.gen_mlp",
            )
        else:
            self.gen_mlp = None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        gen_token_mask: torch.Tensor | None = None,
        token_routing: TokenRouting | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Self Attention
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = moe_forward(
            hidden_states,
            self.mlp,
            self.gen_mlp,
            gen_token_mask,
            token_routing=token_routing,
        )
        return hidden_states, residual


class MammothModa2Qwen2ForCausalLM(nn.Module, SupportsPP):
    def __init__(
        self, *, vllm_config: VllmConfig, prefix: str = "", decoder_layer_type: type[nn.Module] = Mammoth2DecoderLayer
    ):
        super().__init__()

        hf_config = vllm_config.model_config.hf_config
        if hasattr(hf_config, "get_text_config"):
            config = hf_config.get_text_config()
        elif hasattr(hf_config, "text_config"):
            config = hf_config.text_config
        else:
            config = hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.prefix = prefix

        if is_interleaved(vllm_config.model_config.hf_text_config):
            assert config.max_window_layers == config.num_hidden_layers, (
                "Sliding window for some but all layers is not supported. "
                f"This model uses sliding window but `max_window_layers` = {config.max_window_layers} "
                f"is less than `num_hidden_layers` = {config.num_hidden_layers}. Please open an issue "
                "to discuss this feature."
            )

        self.config = config
        self.quant_config = quant_config
        # NOTE: MammothModa2 supports extra generation vocabulary (for image tokens).
        # Token ID range: [gen_vocab_start_index, gen_vocab_start_index + gen_vocab_size).
        # vLLM sampler/processor expects "last dimension of logits == model_config.get_vocab_size()",
        # so we output base+gen logits in compute_logits, and embeddings must accept these IDs.
        self.extra_gen_vocab = bool(getattr(config, "extra_gen_vocab", False))
        # Starting index for generation tokens (used for gen_token_mask).
        self.gen_vocab_start_index = getattr(hf_config, "gen_vocab_start_index", None) or getattr(
            config, "gen_vocab_start_index", None
        )
        self.gen_vocab_size = int(getattr(config, "gen_vocab_size", 0) or 0)

        self.base_vocab_size = int(self.gen_vocab_start_index) if self.extra_gen_vocab else int(config.vocab_size)
        self.org_base_vocab_size = int(getattr(config, "base_vocab_size", self.base_vocab_size))
        # The configuration level (hf_text_config.vocab_size) has been extended to base+gen
        # by the upstream config class. Use config.vocab_size as the total vocab size.
        self.total_vocab_size = int(getattr(config, "vocab_size", self.base_vocab_size))

        if get_pp_group().is_first_rank or (config.tie_word_embeddings and get_pp_group().is_last_rank):
            self.embed_tokens = VocabParallelEmbedding(
                self.base_vocab_size,
                config.hidden_size,
                org_num_embeddings=self.org_base_vocab_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        if self.extra_gen_vocab:
            if get_pp_group().is_first_rank or (config.tie_word_embeddings and get_pp_group().is_last_rank):
                self.gen_embed_tokens = VocabParallelEmbedding(
                    self.gen_vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=f"{prefix}.gen_embed_tokens",
                )
            else:
                self.gen_embed_tokens = PPMissingLayer()
        else:
            self.gen_embed_tokens = None

        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                self.base_vocab_size,
                config.hidden_size,
                org_num_embeddings=self.org_base_vocab_size,
                quant_config=quant_config,
                prefix=f"{prefix}.lm_head",
            )
        else:
            self.lm_head = PPMissingLayer()

        if self.extra_gen_vocab:
            if get_pp_group().is_last_rank:
                self.gen_head = ParallelLMHead(
                    self.gen_vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=f"{prefix}.gen_head",
                )
            else:
                self.gen_head = PPMissingLayer()
        else:
            self.gen_head = None

        self.logits_processor = LogitsProcessor(self.base_vocab_size)
        self.gen_logits_processor = LogitsProcessor(self.gen_vocab_size) if self.extra_gen_vocab else None

        decoder_layer_type = decoder_layer_type or Mammoth2DecoderLayer

        def _make_decoder_layer(*, prefix: str) -> nn.Module:
            try:
                layer_idx = int(prefix.rsplit(".", 1)[-1])
            except Exception:
                layer_idx = 0
            return decoder_layer_type(
                config=config,
                layer_idx=layer_idx,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            _make_decoder_layer,
            prefix=f"{prefix}.layers",
        )

        hidden_size = config.hidden_size

        def _make_empty_intermediate_tensors(
            batch_size: int,
            dtype: torch.dtype,
            device: torch.device,
        ) -> IntermediateTensors:
            return make_empty_intermediate_tensors_with_gen_mask(batch_size, hidden_size, dtype, device)

        self.make_empty_intermediate_tensors = _make_empty_intermediate_tensors
        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

    @property
    def model(self) -> MammothModa2Qwen2ForCausalLM:
        return self

    def get_input_embeddings(
        self,
        input_ids: torch.Tensor,
        *,
        token_routing: TokenRouting | None = None,
    ) -> torch.Tensor:
        """Embed IDs using an optional trusted `_build_token_routing` partition.

        A supplied tuple must describe these IDs' generation/base vocabulary
        membership. Only its cardinality is checked, not uniqueness or coverage.
        Capture instead derives the mask from IDs and uses graph-safe blending.
        """
        if not self.extra_gen_vocab or self.gen_embed_tokens is None:
            return self.embed_tokens(input_ids)

        if _is_graph_capturing(input_ids.device):
            gen_mask = input_ids >= int(self.gen_vocab_start_index)
            # Graph-safe blend: compute both embeddings and select per token.
            # Clamp both lookups so the discarded side stays in-bounds for the
            # table being indexed: base ids clamp to base_vocab_size-1, gen ids
            # clamp to [0, gen_embed_tokens.num_embeddings-1]. Those rows are
            # ignored by where().
            #
            # Deliberately unconditional: the MoE routing specialty
            # (moe_cudagraph.MoERoutingKey) specializes the experts, not this
            # lookup, so ALL_UND / ALL_GEN graphs still embed both tables at
            # capture and on every replay. Specializing embeddings too would
            # need a second key family; until then this is the known tax.
            base_ids = input_ids.clamp(max=self.base_vocab_size - 1)
            base_emb = self.embed_tokens(base_ids)
            gen_ids = (input_ids - int(self.gen_vocab_start_index)).clamp(
                min=0, max=self.gen_embed_tokens.num_embeddings - 1
            )
            gen_emb = self.gen_embed_tokens(gen_ids)
            return torch.where(gen_mask.unsqueeze(-1), gen_emb, base_emb)
        if token_routing is None:
            gen_mask = input_ids >= int(self.gen_vocab_start_index)
            token_routing = _build_token_routing(gen_mask)
        assert token_routing is not None
        gen_pos, base_pos = token_routing

        if gen_pos.numel() + base_pos.numel() != input_ids.numel():
            raise ValueError(
                "token_routing size mismatch: "
                f"routing={gen_pos.numel() + base_pos.numel()}, input_ids={tuple(input_ids.shape)}"
            )
        if gen_pos.numel() == 0:
            return self.embed_tokens(input_ids)
        if base_pos.numel() == 0:
            gen_ids = input_ids - int(self.gen_vocab_start_index)
            return self.gen_embed_tokens(gen_ids)

        flat_ids = input_ids.reshape(-1)
        gen_pos = gen_pos.to(device=flat_ids.device)
        base_pos = base_pos.to(device=flat_ids.device)
        out = torch.empty(
            (flat_ids.shape[0], self.config.hidden_size),
            dtype=self.embed_tokens.weight.dtype,  # type: ignore[attr-defined]
            device=flat_ids.device,
        )

        base_ids = flat_ids.index_select(0, base_pos)
        gen_ids = flat_ids.index_select(0, gen_pos) - int(self.gen_vocab_start_index)
        out.index_copy_(0, base_pos, self.embed_tokens(base_ids))
        out.index_copy_(0, gen_pos, self.gen_embed_tokens(gen_ids))
        return out.view(*input_ids.shape, -1).contiguous()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        """Route generation tokens by ID when IDs are available.

        Direct inputs_embeds-only calls cannot distinguish generation tokens
        by ID: eager execution uses the understanding expert, while capture
        with a generation expert fails closed without a mask. AR wrappers
        preserve raw IDs for the multimodal graph path.
        """
        if get_pp_group().is_first_rank:
            # gen_token_mask: True indicates image generation tokens, which use
            # gen_embed_tokens and gen_mlp. Build the routing metadata once for
            # this pipeline stage and reuse it for embeddings and every layer.
            if self.gen_vocab_start_index is None or input_ids is None:
                gen_token_mask = None
            else:
                gen_token_mask = input_ids >= self.gen_vocab_start_index
            token_routing = _build_token_routing(gen_token_mask)
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                assert input_ids is not None
                hidden_states = self.get_input_embeddings(
                    input_ids,
                    token_routing=token_routing,
                )
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
            gen_token_mask = intermediate_tensors.tensors.get("gen_token_mask")
            token_routing = _build_token_routing(gen_token_mask)

        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
                gen_token_mask,
                token_routing,
            )
            # The vision encoder's deepstack_visual_indexes select which vision
            # layers produce these features. The resulting tensors are keyed
            # 0..N-1 and, as in Qwen3-Omni, are injected into the first N
            # language-model layers.
            if deepstack_input_embeds is not None and idx < len(deepstack_input_embeds):
                hidden_states = hidden_states + deepstack_input_embeds[f"deepstack_input_embeds_{idx}"]

        if not get_pp_group().is_last_rank:
            tensors = {"hidden_states": hidden_states, "residual": residual}
            if gen_token_mask is not None:
                tensors["gen_token_mask"] = gen_token_mask
            return IntermediateTensors(tensors)

        hidden_states, _ = self.norm(hidden_states, residual)

        return hidden_states

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if isinstance(self.lm_head, PPMissingLayer):
            return None
        base_logits = self.logits_processor(self.lm_head, hidden_states)
        if not self.extra_gen_vocab:
            return base_logits
        if self.gen_head is None or isinstance(self.gen_head, PPMissingLayer):
            return base_logits
        assert self.gen_logits_processor is not None
        gen_logits = self.gen_logits_processor(self.gen_head, hidden_states)
        if base_logits is None or gen_logits is None:
            return None
        return torch.cat([base_logits, gen_logits], dim=-1)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()
        if self.quant_config is not None:
            cache_scale_mapper = self.quant_config.get_cache_scale_mapper()
            if cache_scale_mapper is not None:
                weights = cache_scale_mapper.apply(weights)

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue

                name = name.replace(weight_name, param_name)

                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                if name.endswith("scale"):
                    name = maybe_remap_kv_scale_name(name, params_dict)
                    if name is None:
                        continue

                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                if weight_loader == default_weight_loader:
                    weight_loader(param, loaded_weight)
                else:
                    weight_loader(param, loaded_weight, shard_id)
                break
            else:
                if name.endswith(".bias") and name not in params_dict:
                    continue
                name = maybe_remap_kv_scale_name(name, params_dict)
                if name is None:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)

            loaded_params.add(name)

        return loaded_params


class Mammoth3DecoderLayer(Qwen3DecoderLayer):
    """Qwen3 decoder layer with MammothModa2's generation MLP expert."""

    def __init__(
        self,
        config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, cache_config, quant_config, prefix)
        self.moe_enable = moe_enable(config.moe_type, "ffn", layer_idx)
        self.gen_mlp = (
            Qwen3MLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.gen_mlp",
            )
            if self.moe_enable
            else None
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        gen_token_mask: torch.Tensor | None = None,
        token_routing: TokenRouting | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = moe_forward(
            hidden_states,
            self.mlp,
            self.gen_mlp,
            gen_token_mask if self.moe_enable else None,
            token_routing=token_routing if self.moe_enable else None,
        )
        return hidden_states, residual


class MammothModa2Qwen3ForCausalLM(MammothModa2Qwen2ForCausalLM):
    """MammothModa2 generation-aware language model using Qwen3 attention.

    Inherits ``forward`` / ``get_input_embeddings`` from the Qwen2 MoE host, so
    ``gen_token_mask = input_ids >= gen_vocab_start_index`` is derived the same
    way once ``requires_raw_input_tokens`` keeps ``input_ids`` on the mm path.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            decoder_layer_type=Mammoth3DecoderLayer,
        )


def _drop_parent_language_model(model: nn.Module, prefix: str) -> None:
    """Unregister and release the language model built by the Qwen-VL parent ``__init__``.

    The parent builds a stock Qwen LM whose attention layers register in the static
    forward context as ``{prefix}.language_model.model.layers.*``. MammothModa2 replaces
    it with its own LM (``{prefix}.language_model.layers.*``); without this, both sets of
    layers are counted when the KV cache is sized and each gets its own KV blocks.
    """
    old = model.language_model
    if isinstance(old, StageMissingLayer):  # mm_encoder_only
        old = old.__dict__["module"]
    ctx = get_current_vllm_config().compilation_config.static_forward_context
    owned = set(old.modules())
    dropped = [name for name, layer in ctx.items() if layer in owned]
    for name in dropped:
        del ctx[name]
    stale = [name for name in ctx if name.startswith(maybe_prefix(prefix, "language_model."))]
    # A later pipeline rank may hold none of the parent's layers, so only the first
    # rank has to find some; no rank may leave any behind.
    pp_group = get_pp_group()
    must_drop = pp_group.world_size == 1 or pp_group.is_first_rank
    if (must_drop and not dropped) or stale:
        raise RuntimeError(
            f"Unexpected attention registry for the parent language model (dropped {len(dropped)}, left {stale}); "
            "check the Qwen-VL __init__."
        )
    # With torch.compile, the compile wrapper's bytecode hook would keep the module alive.
    for module in owned:
        if isinstance(module, TorchCompileWithNoGuardsWrapper):
            module.cleanup()
    logger.debug("Dropped %d attention layers of the parent language model.", len(dropped))
    del model.language_model, old, owned
    gc.collect()
    torch.accelerator.empty_cache()


class _MammothModa2T2ITokenConstraints:
    """Apply AR-grid constraints using metadata refreshed outside graph replay."""

    def _cache_runtime_additional_information(self, runtime_infos: Any) -> None:
        self._last_runtime_additional_information = runtime_infos if isinstance(runtime_infos, list) else None

    def update_decode_step_metadata(self, **kwargs: Any) -> None:
        if "runtime_additional_information" in kwargs:
            self._cache_runtime_additional_information(kwargs["runtime_additional_information"])

    def _apply_t2i_token_constraints(self, logits: torch.Tensor) -> torch.Tensor:
        """Applies per-request token constraints.

        - For T2I requests: constrain AR grid tokens (force EOL at row end and
          restrict intra-row sampling to visual token range).
        - For non-T2I (text/understanding/chat) requests: disallow sampling
          from the extra generation vocabulary (image tokens) to prevent
          accidentally emitting visual-token sequences.
        """
        if logits is None or not isinstance(logits, torch.Tensor):
            return logits

        runtime_infos = self._last_runtime_additional_information

        if not runtime_infos:
            # Dummy/profile runs and CUDA-graph capture have no per-request info.
            return logits

        neg_inf = -float("inf")
        num_reqs = int(logits.shape[0])
        for i in range(num_reqs):
            if i >= len(runtime_infos):
                continue
            runtime_info = runtime_infos[i] if isinstance(runtime_infos[i], dict) else {}
            meta = _runtime_meta(runtime_info)
            if not _is_t2i(meta):
                # Text/understanding/chat: forbid sampling from the extra gen vocab.
                logits[i, self.language_model.base_vocab_size :] = neg_inf
                continue

            ar_width = _first_int(meta["ar_width"])
            eol_token_id = _first_int(meta["eol_token_id"])
            visual_start = _first_int(meta["visual_token_start_id"])
            visual_end = _first_int(meta["visual_token_end_id"])
            if "generated_len" not in runtime_info:
                # Missing length is not column 0. Leave this row unconstrained
                # rather than applying the wrong visual/EOL mask. Live decode
                # always stamps it, so reaching this branch means the refresh
                # regressed; warn once so it is visible at the default log level.
                logger.warning_once(
                    "MammothModa2 t2i row has no generated_len; leaving it "
                    "unconstrained. Check the update_decode_step_metadata refresh."
                )
                continue
            row = logits[i]
            generated_len = runtime_info["generated_len"]
            if isinstance(generated_len, torch.Tensor):
                # The MRv2 count lives on the device. A Python branch on it
                # would synchronize with the host for every generated token.
                at_eol = generated_len.remainder(ar_width + 1) == ar_width
                eol_logit = row[eol_token_id].masked_fill(~at_eol, neg_inf)
                row[:visual_start] = neg_inf
                row[visual_end + 1 :] = neg_inf
                row[visual_start : visual_end + 1].masked_fill_(at_eol, neg_inf)
                row[eol_token_id] = eol_logit
                continue

            column_id = int(generated_len) % (ar_width + 1)
            if column_id == ar_width:
                # End-of-row token: only allow eol.
                eol_logit = row[eol_token_id].clone()
                row.fill_(neg_inf)
                row[eol_token_id] = eol_logit
            else:
                # Intra-row tokens: only allow visual tokens (explicitly forbid eol).
                row[:visual_start] = neg_inf
                row[visual_end + 1 :] = neg_inf
                row[eol_token_id] = neg_inf

        return logits


@MULTIMODAL_REGISTRY.register_processor(
    MammothModa2ARMultiModalProcessor,
    info=MammothModa2ARProcessingInfo,
    dummy_inputs=MammothModa2ARDummyInputsBuilder,
)
class MammothModa2ARForConditionalGeneration(_MammothModa2T2ITokenConstraints, Qwen2_5_VLForConditionalGeneration):
    """Replaces the language backbone with MoE within the Qwen2_5_VLForConditionalGeneration multi-modal framework."""

    have_multimodal_outputs = True
    # Keep input_ids on the mm CUDA-graph path so gen_token_mask can be derived
    # inside capture and replay. Otherwise vLLM passes inputs_embeds only,
    # input_ids stays None, and the und/gen MoE routing silently routes every
    # token to the understanding expert.
    requires_raw_input_tokens = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            # Skip generation-side (DiT/VAE) weights as they do not belong to the AR stage.
            "gen_image_condition_refiner.": None,
            "gen_transformer.": None,
            "gen_vae.": None,
            # LLM backbone: checkpoint uses the llm_model.* prefix.
            # Extra generation vocab (image tokens) weights: mapped separately to the vLLM language_model submodule.
            "llm_model.model.language_model.gen_embed_tokens.": "language_model.gen_embed_tokens.",
            "llm_model.gen_head.": "language_model.gen_head.",
            "llm_model.model.language_model.": "language_model.",
            "llm_model.model.visual.": "visual.",
            "llm_model.lm_head.": "language_model.lm_head.",
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        _enable_moe_routing_cudagraph_specialize(vllm_config)
        # Switch hf_config to the AR sub-config to ensure the Qwen2.5-VL path receives the correct type.
        mammoth_cfg = vllm_config.model_config.hf_config
        ar_hf_config = getattr(mammoth_cfg, "llm_config", mammoth_cfg)
        ar_vllm_config = vllm_config.with_hf_config(ar_hf_config, architectures=vllm_config.model_config.architectures)
        # Initialize multi-modal components like the vision tower first.
        super().__init__(vllm_config=ar_vllm_config, prefix=prefix)
        _drop_parent_language_model(self, prefix)
        # Replace with the custom MoE language model.
        lm_hf_config = getattr(
            ar_vllm_config.model_config.hf_config, "text_config", ar_vllm_config.model_config.hf_config
        )
        self.language_model = init_vllm_registered_model(
            vllm_config=ar_vllm_config,
            prefix=maybe_prefix(prefix, "language_model"),
            hf_config=lm_hf_config,
            architectures=["MammothModa2Qwen2ForCausalLM"],
        )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

        # The MRv2 sampling context refreshes this cache with a count per logit row,
        # including when graph replay skips Python forward.
        self._last_runtime_additional_information: list[dict[str, Any]] | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ):
        # Forward kwargs carry request metadata. Sampling adds the current grid
        # position outside forward, including on graph replay.
        if "runtime_additional_information" in kwargs:
            self._cache_runtime_additional_information(kwargs["runtime_additional_information"])
        hidden_states = super().forward(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        if isinstance(hidden_states, IntermediateTensors) and not get_pp_group().is_last_rank:
            return hidden_states
        # NOTE: gpu_model_runner._dummy_run performs hidden_states[logit_indices] after forward.
        # We must ensure text_hidden_states is a torch.Tensor to avoid errors when
        # indexing (which happens if it's a list/tuple).
        if isinstance(hidden_states, IntermediateTensors):
            text_hidden_states = hidden_states["hidden_states"]
            out_intermediate_tensors = hidden_states
        elif isinstance(hidden_states, list):
            text_hidden_states = hidden_states[0]
            out_intermediate_tensors = None
        else:
            text_hidden_states = hidden_states
            out_intermediate_tensors = None

        return OmniOutput(
            text_hidden_states=text_hidden_states,
            multimodal_outputs={},
            intermediate_tensors=out_intermediate_tensors,
        )

    def compute_logits(self, hidden_states: torch.Tensor | OmniOutput, *args, **kwargs):
        if isinstance(hidden_states, OmniOutput):
            hidden_states = hidden_states.text_hidden_states
        self.update_decode_step_metadata(**kwargs)
        logits = super().compute_logits(hidden_states)
        if isinstance(logits, torch.Tensor):
            logits = self._apply_t2i_token_constraints(logits)
        return logits


class MammothModa2Qwen3ProcessingInfo(Qwen3VLProcessingInfo):
    """Qwen3-VL processing using MammothModa2's nested AR configuration."""

    def get_hf_config(self):
        mammoth_cfg: Mammothmoda2Config = self.ctx.get_hf_config(Mammothmoda2Config)
        return mammoth_cfg.llm_config

    def get_hf_processor(self, **kwargs: object) -> Qwen3VLProcessor:
        # The MammothModa2 repository does not ship tokenizer_config.json, so
        # AutoProcessor otherwise resolves only the image processor and leaves
        # Qwen3-VL's image placeholder undefined.
        return self.ctx.get_hf_processor(
            Qwen3VLProcessor,
            use_fast=kwargs.pop("use_fast", True),
            **kwargs,
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None}


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=MammothModa2Qwen3ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class MammothModa2Qwen3ARForConditionalGeneration(_MammothModa2T2ITokenConstraints, Qwen3VLForConditionalGeneration):
    """MammothModa2-Dev Qwen3-VL stage for understanding and generation."""

    requires_raw_input_tokens = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "llm_model.model.visual.": "visual.",
            "llm_model.lm_head.": "language_model.lm_head.",
            "llm_model.model.language_model.gen_embed_tokens.": "language_model.gen_embed_tokens.",
            "llm_model.model.language_model.": "language_model.",
            "llm_model.gen_head.": "language_model.gen_head.",
            "gen_image_condition_refiner.": None,
            "gen_transformer.": None,
            "gen_vae.": None,
            "gen_tokenizer.": None,
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        _enable_moe_routing_cudagraph_specialize(vllm_config)
        mammoth_cfg = vllm_config.model_config.hf_config
        ar_hf_config = getattr(mammoth_cfg, "llm_config", mammoth_cfg)
        ar_vllm_config = vllm_config.with_hf_config(
            ar_hf_config,
            architectures=vllm_config.model_config.architectures,
        )
        super().__init__(vllm_config=ar_vllm_config, prefix=prefix)
        _drop_parent_language_model(self, prefix)
        text_config = ar_hf_config.text_config
        self.language_model = MammothModa2Qwen3ForCausalLM(
            vllm_config=ar_vllm_config.with_hf_config(text_config),
            prefix=maybe_prefix(prefix, "language_model"),
        )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors
        self._last_runtime_additional_information: list[dict[str, Any]] | None = None

    def forward(self, *args, **kwargs):
        if "runtime_additional_information" in kwargs:
            self._cache_runtime_additional_information(kwargs["runtime_additional_information"])
        return super().forward(*args, **kwargs)

    def compute_logits(self, hidden_states: torch.Tensor, *args, **kwargs):
        self.update_decode_step_metadata(**kwargs)
        logits = super().compute_logits(hidden_states)
        if isinstance(logits, torch.Tensor):
            return self._apply_t2i_token_constraints(logits)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


@MULTIMODAL_REGISTRY.register_processor(
    MammothModa2ARMultiModalProcessor,
    info=MammothModa2ARProcessingInfo,
    dummy_inputs=MammothModa2ARDummyInputsBuilder,
)
class MammothModa2ForConditionalGeneration(nn.Module, SupportsMultiModal, SupportsPP):
    # Ensure vllm_omni/worker/gpu_model_runner.py's `extract_multimodal_outputs` follows
    # the OmniOutput branch to retrieve text_hidden_states as a pure torch.Tensor,
    # preventing errors in `hidden_states[logit_indices]` due to type mismatch (list/tuple).
    have_multimodal_outputs = True

    multimodal_cpu_fields = {"image_grid_thw", "video_grid_thw"}
    merge_by_field_config = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        # Consistent with Qwen2_5OmniForConditionalGeneration: instance-level flag.
        self.have_multimodal_outputs = True
        self.vllm_config = vllm_config
        cfg = vllm_config.model_config.hf_config
        self.model_stage = vllm_config.model_config.model_stage
        self.multimodal_config = vllm_config.model_config.multimodal_config

        # For debugging/alignment with qwen2.5-omni: explicitly nullify unused stages.
        self.ar = None
        self.dit = None
        self.vae = None

        if self.model_stage == "ar":
            # AR stage: multi-modal + MoE text.
            self.ar = init_vllm_registered_model(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "ar"),
                hf_config=cfg.llm_config if hasattr(cfg, "llm_config") else cfg.text_config,
                architectures=[
                    "MammothModa2Qwen3ARForConditionalGeneration"
                    if getattr(cfg.llm_config, "model_type", "") == "mammothmoda2_qwen3_vl"
                    else "MammothModa2ARForConditionalGeneration"
                ],
            )
            self.model = self.ar
            # Keep input_ids for MoE routing and refresh metadata during sampling.
            self.requires_raw_input_tokens = True
            self.mrv2_sampling_needs_runtime_info = True
        elif self.model_stage == "dit":
            self.dit = init_vllm_registered_model(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "dit"),
                # NOTE: init_vllm_registered_model -> VllmConfig.with_hf_config requires a
                # transformers.PretrainedConfig; however, Mammothmoda2Config.gen_dit_config
                # is a dict (diffusers config). The DiT stage hf_config still uses the
                # top-level Mammothmoda2Config, and the DiT module reads its own
                # gen_dit_config / gen_vae_config dicts.
                hf_config=cfg,
                architectures=["MammothModa2DiTPipeline"],
            )
            self.model = self.dit
        elif self.model_stage == "vae":
            # Reserved: VAEs not implemented yet; raise explicit error.
            raise NotImplementedError("MammothModa2 VAE stage not implemented yet.")
        else:
            raise ValueError(f"Unsupported model_stage: {self.model_stage}")

        # Expose intermediate tensor factory for PP if provided by the submodule.
        self.make_empty_intermediate_tensors = getattr(self.model, "make_empty_intermediate_tensors", lambda: None)

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int):  # noqa: ARG003
        return Qwen2_5_VLForConditionalGeneration.get_placeholder_str(modality, i)

    def get_language_model(self) -> nn.Module:
        if hasattr(self.model, "get_language_model"):
            return self.model.get_language_model()
        return self.model

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(self.model, MammothModa2Qwen3ARForConditionalGeneration):
            return self.model.embed_input_ids(
                input_ids,
                multimodal_embeddings=multimodal_embeddings,
                is_multimodal=is_multimodal,
            )
        return SupportsMultiModal.embed_input_ids(
            self,
            input_ids,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def get_multimodal_embeddings(self, **kwargs: object):
        # Backward compatibility: route through embed_multimodal.
        return self.embed_multimodal(**kwargs)

    def embed_multimodal(self, **kwargs: object):
        if hasattr(self.model, "embed_multimodal"):
            return self.model.embed_multimodal(**kwargs)
        if hasattr(self.model, "get_multimodal_embeddings"):
            return self.model.get_multimodal_embeddings(**kwargs)
        return []

    def get_input_embeddings(self, input_ids: torch.Tensor, multimodal_embeddings=None) -> torch.Tensor:
        if hasattr(self.model, "get_input_embeddings"):
            return self.model.get_input_embeddings(input_ids, multimodal_embeddings=multimodal_embeddings)
        # DiT stage does not consume token embeddings from `input_ids`; it uses
        # condition embeddings passed via additional_information.
        # However, vLLM's generation runner may still request token embeddings
        # to populate `inputs_embeds` buffers, so we provide a dummy tensor.
        if self.model_stage == "dit":
            hidden_size = int(self.vllm_config.model_config.get_hidden_size())
            try:
                target_dtype = next(self.model.parameters()).dtype
            except StopIteration:
                target_dtype = self.vllm_config.model_config.dtype
            return torch.zeros(
                (input_ids.numel(), hidden_size),
                device=input_ids.device,
                dtype=target_dtype,
            )
        raise NotImplementedError("Underlying model does not implement get_input_embeddings")

    def forward(self, *args, **kwargs) -> OmniOutput | torch.Tensor:
        out = self.model(*args, **kwargs)
        if isinstance(out, OmniOutput):
            return out
        if isinstance(out, list):
            out = out[0]
        return OmniOutput(text_hidden_states=out, multimodal_outputs={}, intermediate_tensors=None)

    def update_decode_step_metadata(self, **kwargs: Any) -> None:
        inner = getattr(self, "model", None)
        update = getattr(inner, "update_decode_step_metadata", None)
        if callable(update):
            update(**kwargs)

    @contextmanager
    def mrv2_sampling_context(
        self,
        *,
        req_ids: list[str],
        num_output_tokens: torch.Tensor,
        runtime_additional_information: list[dict[str, Any]],
        num_logits_per_req: list[int] | None = None,
    ) -> Iterator[None]:
        """Align request metadata with the sampler's logits rows for this step."""
        sampling_infos = runtime_additional_information
        if num_logits_per_req is not None:
            sampling_infos = [
                info for info, count in zip(sampling_infos, num_logits_per_req, strict=True) for _ in range(count)
            ]
        if any(_is_t2i(_runtime_meta(info)) for info in sampling_infos):
            lengths = num_output_tokens.clamp_min(0).unbind()
            sampling_infos = [
                dict(info, generated_len=length) for info, length in zip(sampling_infos, lengths, strict=True)
            ]

        self.update_decode_step_metadata(runtime_additional_information=sampling_infos)
        try:
            yield
        finally:
            self.update_decode_step_metadata(runtime_additional_information=runtime_additional_information)

    def compute_logits(self, hidden_states: torch.Tensor | OmniOutput, *args, **kwargs):
        if isinstance(hidden_states, OmniOutput):
            hidden_states = hidden_states.text_hidden_states
        if hasattr(self.model, "compute_logits"):
            return self.model.compute_logits(hidden_states, *args, **kwargs)
        return None

    def get_dummy_runtime_additional_information(self, num_reqs: int) -> list[dict[str, object]]:
        if self.model_stage != "dit":
            raise RuntimeError(
                f"get_dummy_runtime_additional_information only valid for dit stage, got {self.model_stage}"
            )
        if self.dit is None:
            raise RuntimeError("dit stage model is not initialized")
        if not hasattr(self.dit, "get_dummy_runtime_additional_information"):
            raise AttributeError("dit model missing get_dummy_runtime_additional_information")
        return self.dit.get_dummy_runtime_additional_information(num_reqs)

    def load_weights(self, weights):
        if self.model_stage == "ar":
            if self.ar is None or not hasattr(self.ar, "load_weights"):
                return set()
            loaded = self.ar.load_weights(weights)
            return add_prefix_to_loaded_weights(loaded, "ar")
        if self.model_stage == "dit":
            if self.dit is None or not hasattr(self.dit, "load_weights"):
                return set()
            loaded = self.dit.load_weights(weights)
            return add_prefix_to_loaded_weights(loaded, "dit")
        if self.model_stage == "vae":
            return set()
        raise ValueError(f"Unsupported model_stage: {self.model_stage}")
