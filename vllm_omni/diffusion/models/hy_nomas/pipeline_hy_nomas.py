# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from glob import escape as escape_glob
from itertools import groupby
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from vllm.logger import init_logger
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.diffusion.compile import regionally_compile
from vllm_omni.diffusion.data import ARDiffusionChunkMetadata, DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import get_sp_group
from vllm_omni.diffusion.distributed.ulysses_transport import AUTO, NCCL
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.interaction.mixin import InteractionMixin
from vllm_omni.diffusion.interaction.types import ChunkMediaSpec
from vllm_omni.diffusion.media import (
    DiffusionMediaOutput,
    VideoMediaOutput,
    VideoTensorEncoding,
    VideoTensorLayout,
    VideoTensorSpec,
    VideoValueRange,
)
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.hy_nomas.configuration_hy_nomas import (
    REQUIRED_FILES,
    HyNomasARConfig,
)
from vllm_omni.diffusion.models.hy_nomas.decoder import PixelUMMDecoder
from vllm_omni.diffusion.models.hy_nomas.history import HyNomasHistoryFrame, action_tails, recent_history
from vllm_omni.diffusion.models.hy_nomas.history_archive import HyNomasHistoryArchive
from vllm_omni.diffusion.models.hy_nomas.history_sampling import (
    ARCHIVED_HISTORY_MODES,
    history_frame_indices,
    select_history,
    selected_layers,
    selected_mask,
)
from vllm_omni.diffusion.models.hy_nomas.hy_nomas_transformer import (
    build_transformer,
    load_component_weights,
    load_transformer_weights,
    validate_sequence_parallelism,
)
from vllm_omni.diffusion.models.hy_nomas.interaction import HyNomasInteractionSession, validate_camera_payload
from vllm_omni.diffusion.models.hy_nomas.processing_hy_nomas import (
    action_conditioning,
    normalize_request,
    plan_chunks,
    prepare_camera,
)
from vllm_omni.diffusion.models.hy_nomas.scheduler import EulerSolver
from vllm_omni.diffusion.models.hy_nomas.text_encoder import TextEncoder
from vllm_omni.diffusion.models.hy_nomas.undo import HyNomasUndoCheckpoint, archived_layers, archived_rows
from vllm_omni.diffusion.models.interface import SupportsComponentDiscovery
from vllm_omni.diffusion.offloader.config import (
    DIT_COMPONENT,
    TEXT_ENCODER_COMPONENT,
    OffloadStrategy,
    parse_offload_components,
    resolve_offload_strategy,
)
from vllm_omni.diffusion.offloader.sequential_backend import (
    apply_sequential_offload,
    remove_sequential_offload,
    sequential_offload_component,
)
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.errors import OmniClientError
from vllm_omni.experimental.ar_diffusion.capability import (
    ARDiffusionKVBranchSpec,
    ARDiffusionKVCacheSpec,
    ARDiffusionSegmentedKVSpec,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionTickRequest
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

logger = init_logger(__name__)


def build_model_config(sp_size: int = 1, ulysses_a2a_backend: str = NCCL, cuda_graphs: bool = False) -> DictConfig:
    return DictConfig(
        {
            "text_len": 1280,
            "parallelism": {"sp_size": sp_size, "ulysses_a2a_backend": ulysses_a2a_backend, "cuda_graphs": cuda_graphs},
            "normalize_displacement_per_video": True,
            "inference": {
                "cache_noise_sigma": 0.206897,
                "normalize_relative_to_first_frame": True,
                "normalize_framewise": True,
                "normalize_displacement": True,
                "trajectory_translation_scale": 1.0,
                "trajectory_rotation_scale": 2.5,
            },
        }
    )


def read_component_config(root: Path, component: str, filename: str, class_name: str) -> dict[str, Any]:
    path = root / component / filename
    config = json.loads(path.read_text())
    if not isinstance(config, dict) or config.get("_class_name") != class_name:
        raise ValueError(f"Hy-Nomas expects {class_name} in {path}.")
    return config


def build_decoder(config: dict[str, Any], device: torch.device, *, fp8_checkpoint: Path | None = None) -> nn.Module:
    """Construct the native decoder with BF16 activations and optional serialized FP8 weights."""
    kwargs = {name: value for name, value in config.items() if not name.startswith("_")}
    with set_default_torch_dtype(torch.bfloat16), torch.device(device):
        vae = PixelUMMDecoder(**kwargs, fp8_checkpoint=fp8_checkpoint)
    return vae.eval().requires_grad_(False)


def _validate_compile(config: object) -> bool:
    if getattr(config, "enforce_eager", False):
        return False
    if (g := getattr(config, "diffusion_compile_granularity", "regional")) != "regional":
        err = (
            "Hy-Nomas does not support full transformer compilation; "
            "use diffusion_compile_granularity='regional' or enforce_eager=True."
        )
        raise ValueError(err if g == "full" else f"Unsupported Hy-Nomas diffusion_compile_granularity: {g!r}")
    return True


def validate_config(config: OmniDiffusionConfig) -> None:
    from vllm_omni.diffusion.executor.abstract import DiffusionExecutor
    from vllm_omni.diffusion.executor.uniproc_executor import UniProcDiffusionExecutor

    # Keep the qualified executor profile and scope decoder SDPA changes to a worker.
    implicit_uni = config.distributed_executor_backend is None and (config.num_gpus or 1) == 1
    if implicit_uni or issubclass(DiffusionExecutor.get_class(config), UniProcDiffusionExecutor):
        raise ValueError("Hy-Nomas requires process isolation; set distributed_executor_backend='mp' or 'ray'.")
    parallel = config.parallel_config
    if parallel.world_size != parallel.ulysses_degree or parallel.use_hsdp:
        raise ValueError("Hy-Nomas only supports Ulysses SP, without TP, PP, DP, CFG parallelism or HSDP.")
    if 16 % parallel.ulysses_degree:
        raise ValueError("Hy-Nomas ulysses_degree must divide its 16 attention heads.")
    if parallel.ulysses_mode != "strict":
        raise ValueError("Hy-Nomas requires strict Ulysses SP.")
    if parallel.ulysses_overlap_chunks > 0:
        raise ValueError("Hy-Nomas does not support ulysses_overlap_chunks.")
    # The copy engine is opt-in: auto keeps NCCL, and an explicit copy_engine is validated per group at first use.
    if parallel.ulysses_a2a_backend == AUTO:
        parallel.ulysses_a2a_backend = NCCL
    if parallel.vae_patch_parallel_size != 1 or parallel.text_encoder_tp_size != 1 or parallel.enable_expert_parallel:
        raise ValueError("Hy-Nomas does not support VAE, text encoder or expert parallelism.")
    if config.dtype != torch.bfloat16:
        raise ValueError("Hy-Nomas requires dtype=bfloat16.")
    if config.cache_backend not in (None, "none"):
        raise ValueError("Hy-Nomas does not support a diffusion cache backend.")
    if config.quantization_config is not None or config.lora_path:
        raise ValueError(
            "Hy-Nomas requires an unquantized DiT without LoRA. Use pixelumm_fp8_checkpoint for FP8 decoding."
        )
    if config.flow_shift not in (None, 5.0):
        raise ValueError("Hy-Nomas requires flow_shift=5.")
    _validate_compile(config)
    if resolve_offload_strategy(config) not in (OffloadStrategy.NONE, OffloadStrategy.MODEL_LEVEL):
        raise ValueError("Hy-Nomas supports module CPU offload; layer offload is not supported.")
    custom = config.custom_pipeline_args or {}
    allowed = {
        "text_encoder",
        "decoder_parallel_mode",
        "pixelumm_fp8_checkpoint",
        *(f"ar_{name}" for name in HyNomasARConfig.__dataclass_fields__),
    }
    if custom.keys() - allowed:
        raise ValueError(f"Unsupported Hy-Nomas custom_pipeline_args: {sorted(custom.keys() - allowed)}")
    if "pixelumm_fp8_checkpoint" in custom:
        path = custom["pixelumm_fp8_checkpoint"]
        if not isinstance(path, str) or not path.endswith(".safetensors") or not Path(path).expanduser().is_file():
            raise ValueError("pixelumm_fp8_checkpoint must name a local safetensors file on every worker")
    decoder_mode = custom.get("decoder_parallel_mode", "none")
    if decoder_mode not in ("none", "window", "halo", "hybrid"):
        raise ValueError("Hy-Nomas decoder_parallel_mode must be none, window, halo, or hybrid.")
    if decoder_mode != "none" and parallel.ulysses_degree <= 1:
        raise ValueError("Hy-Nomas distributed decoder parallelism requires more than one Ulysses rank.")
    HyNomasARConfig.from_args(custom)
    if config.step_execution and not config.streaming_output:
        raise ValueError("Hy-Nomas step execution requires streaming_output=true.")
    if config.step_execution:
        from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
        from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner

        runner_cls = DiffusionEngine.resolve_model_runner_class(
            engine_backend=getattr(config, "engine_backend", None),
            diffusion_model_runner_cls=getattr(config, "diffusion_model_runner_cls", None),
        )
        if not issubclass(runner_cls, ARDiffusionModelRunner):
            raise ValueError("Hy-Nomas step execution requires ARDiffusionModelRunner.")
    text_encoder = custom.get("text_encoder")
    if "text_encoder" in custom and (not isinstance(text_encoder, str) or not text_encoder.strip()):
        raise ValueError("Hy-Nomas text_encoder must be a nonempty model ID or local path.")


def _as_versioned_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_inference():
        return tensor
    with torch.inference_mode(False), torch.no_grad():
        return torch.empty_like(tensor).copy_(tensor)


@dataclass
class HyNomasSession:
    height: int
    width: int
    seed: int
    noise: torch.Tensor
    generator: torch.Generator
    decoder: Any
    history_mask: torch.Tensor
    latent_frames: int = 0
    segments: int = 0
    tick_index: int = 0
    emitted_frames: int = 0
    # Original masks are retained separately from per-forward visibility masks.
    action_tails: list[tuple[int, int, int]] = field(default_factory=list)
    offline_cache: list[dict[str, torch.Tensor]] | None = None
    noise_generator: torch.Generator | None = None
    history_frames: list[HyNomasHistoryFrame] = field(default_factory=list)
    history_archive: HyNomasHistoryArchive | None = None
    undo: HyNomasUndoCheckpoint | None = None


class HyNomasPipeline(nn.Module, InteractionMixin, SupportsComponentDiscovery):
    supports_step_execution: ClassVar[bool] = True
    supports_chunk_step_grouping: ClassVar[bool] = True
    # Generic warmup uses two steps and CFG=0, which the distilled checkpoint does not support.
    dummy_run_num_frames: ClassVar[int] = 0
    _dit_modules: ClassVar[list[str]] = ["transformer"]
    _encoder_modules: ClassVar[list[str]] = ["text_encoder"]
    _vae_modules: ClassVar[list[str]] = ["vae"]

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = ""):
        super().__init__()
        del prefix
        validate_config(od_config)
        self.od_config = od_config
        self.device = get_local_device()
        if self.device.type != "cuda":
            raise ValueError("Hy-Nomas requires CUDA.")
        self.decoder_parallel_mode = (od_config.custom_pipeline_args or {}).get("decoder_parallel_mode", "none")
        self.initialize_ar(od_config.custom_pipeline_args or {})
        self.sp_size = od_config.parallel_config.ulysses_degree
        self.target_dtype = torch.bfloat16
        self._cpu_offload = False
        self._vae_offloaded = False
        root = Path(od_config.model)
        text_encoder_override = (od_config.custom_pipeline_args or {}).get("text_encoder")
        if not root.is_dir():
            root = Path(
                download_weights_from_hf_specific(
                    od_config.model,
                    cache_dir=None,
                    allow_patterns=[
                        *REQUIRED_FILES,
                        *([] if text_encoder_override is not None else ["text_encoder/*", "tokenizer/*"]),
                    ],
                    revision=od_config.revision,
                    require_all=True,
                )
            )
        for relative in REQUIRED_FILES:
            if not (root / relative).is_file():
                raise FileNotFoundError(f"Missing Hy-Nomas checkpoint: {root / relative}")
        index = json.loads((root / "modular_model_index.json").read_text())
        if not isinstance(index, dict) or index.get("_class_name") != "HyNomasModularPipeline":
            raise ValueError("Hy-Nomas requires a HyNomasModularPipeline checkpoint.")
        transformer_config = read_component_config(root, "transformer", "config.json", "HyNomasTransformer3DModel")
        decoder_config = read_component_config(root, "decoder", "config.json", "PixelUMMDecoder")
        scheduler_config = read_component_config(
            root, "scheduler", "scheduler_config.json", "FlowMatchEulerDiscreteScheduler"
        )
        if scheduler_config.get("shift") != 5.0 or scheduler_config.get("num_train_timesteps") != 1000:
            raise ValueError("Hy-Nomas requires a 1000-timestep Euler scheduler with shift=5.")
        if any(
            scheduler_config.get(name)
            for name in (
                "use_dynamic_shifting",
                "invert_sigmas",
                "shift_terminal",
                "stochastic_sampling",
                "use_beta_sigmas",
                "use_exponential_sigmas",
                "use_karras_sigmas",
            )
        ):
            raise ValueError("Hy-Nomas requires the checkpoint's standard deterministic Euler schedule.")
        text_encoder = text_encoder_override or str(root / "text_encoder")
        validate_sequence_parallelism(self.sp_size)
        self.args = build_model_config(
            self.sp_size, od_config.parallel_config.ulysses_a2a_backend, od_config.diffusion_use_graph
        )
        fp8_file = (od_config.custom_pipeline_args or {}).get("pixelumm_fp8_checkpoint")
        fp8_path = Path(fp8_file).expanduser().absolute() if fp8_file else None
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=od_config.model,
                subfolder="transformer",
                revision=od_config.revision,
                prefix="transformer.",
                fall_back_to_pt=False,
            ),
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=str(fp8_path.parent) if fp8_path else od_config.model,
                subfolder=None if fp8_path else "decoder",
                revision=None if fp8_path else od_config.revision,
                prefix="vae.",
                fall_back_to_pt=False,
                allow_patterns_overrides=[escape_glob(str(fp8_path))] if fp8_path else None,
                weight_name_patterns=("decoder.*",) if fp8_path else None,
            ),
        ]
        self.transformer = build_transformer(self.args, self.device, transformer_config)
        self.text_encoder = (
            TextEncoder(
                text_encoder_path=text_encoder,
                tokenizer_path=text_encoder_override or str(root / "tokenizer"),
                device=self.device,
            )
            .eval()
            .requires_grad_(False)
        )
        self.vae = build_decoder(decoder_config, self.device, fp8_checkpoint=fp8_path)
        # Error propagation must not allocate device memory after an OOM.
        self._sp_error_status = (
            torch.empty(1, dtype=torch.int32, device=next(self.vae.parameters()).device) if self.sp_size > 1 else None
        )
        if self.decoder_parallel_mode != "none":
            group = get_sp_group().ulysses_group
            if dist.get_global_rank(group, 0) != 0:
                raise ValueError("Hy-Nomas decoder output rank must match the executor's global rank 0.")
            self.vae.configure_distributed_decode(
                group, output_rank=0, mode=self.decoder_parallel_mode, validate_inputs=False
            )
            logger.info(
                "Hy-Nomas PixelUMM %s decoding enabled with SP%d and output rank 0.",
                self.decoder_parallel_mode,
                self.sp_size,
            )
        self.s_ratio = self.vae.spatial_compression_ratio
        self.patch_size = self.transformer.patch_size
        self.in_channels = self.transformer.config.in_channels
        self.num_double_blocks = len(self.transformer.double_blocks)
        self.heads_num = self.transformer.heads_num
        self.hidden_size = self.transformer.hidden_size
        self.cache_noise_sigma = float(self.args.inference.cache_noise_sigma)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = set()
        components = set()
        for component, entries in groupby(weights, key=lambda item: item[0].partition(".")[0]):
            if component not in {"transformer", "vae"}:
                raise ValueError(f"Unexpected Hy-Nomas component weight: {component}")
            if component in components:
                raise ValueError(f"Duplicate Hy-Nomas component weight stream: {component}")
            components.add(component)
            module = getattr(self, component)
            stream = ((name.partition(".")[2], value) for name, value in entries)
            if component == "transformer":
                names = load_transformer_weights(module, stream)
            elif hasattr(module, "load_weights"):
                # The native decoder stacks the checkpoint's q/k/v and gate/up projections.
                names = module.load_weights(stream)
            else:
                names = load_component_weights(module, stream)
            loaded.update(f"{component}.{name}" for name in names)
        if components != {"transformer", "vae"}:
            raise ValueError(
                f"Hy-Nomas checkpoint is missing component weights: {sorted({'transformer', 'vae'} - components)}"
            )
        loaded.update(f"text_encoder.{name}" for name, _ in self.text_encoder.named_parameters())
        return loaded

    def setup_compile(self) -> None:
        if _validate_compile(od_config := getattr(self, "od_config", None)):
            dynamic = True if od_config is None else getattr(od_config, "diffusion_compile_dynamic", True)
            opts = {"triton.cudagraphs": False, "triton.cudagraph_trees": False}
            regionally_compile(self.transformer, dynamic=dynamic, options=opts)

    @contextmanager
    def _component_context(self, module: nn.Module):
        if self._resident_component_id == id(module):
            yield
            return
        residency = sequential_offload_component(module) if self._cpu_offload else nullcontext()
        previous = self._resident_component_id
        # vLLM disables cuDNN SDPA on import; retain the reference component backend policy.
        try:
            with (
                residency,
                sdpa_kernel(
                    [
                        SDPBackend.CUDNN_ATTENTION,
                        SDPBackend.FLASH_ATTENTION,
                        SDPBackend.EFFICIENT_ATTENTION,
                        SDPBackend.MATH,
                    ]
                ),
            ):
                self._resident_component_id = id(module)
                yield
        finally:
            self._resident_component_id = previous

    def enable_omni_model_cpu_offload(
        self,
        *,
        device: torch.device,
        pin_memory: bool = True,
        use_hsdp: bool = False,
        offload_components: frozenset[str] | None = None,
    ) -> None:
        if use_hsdp:
            raise ValueError("Hy-Nomas does not support HSDP.")
        if offload_components is not None:
            offload_components = parse_offload_components(offload_components)
        if self._cpu_offload:
            return
        dits = [self.transformer] if offload_components is None or DIT_COMPONENT in offload_components else []
        stages = [self.text_encoder, self.vae]
        selected = (
            stages
            if offload_components is None
            else ([self.text_encoder] if TEXT_ENCODER_COMPONENT in offload_components else [])
        )
        # Resident components still need hooks to offload selected DiTs before they run.
        apply_sequential_offload(
            dit_modules=[self.transformer],
            encoder_modules=stages,
            device=device,
            pin_memory=pin_memory,
            offload_initial_dits=bool(dits),
            offload_dit_modules=dits,
            offload_encoder_modules=selected,
        )
        self._cpu_offload = True
        # Only the all-components profile stages the VAE; naming dit/text_encoder
        # leaves it resident even though the pipeline as a whole is "offloaded".
        self._vae_offloaded = offload_components is None

    def disable_omni_model_cpu_offload(self) -> None:
        if self._cpu_offload:
            remove_sequential_offload([self.transformer, self.text_encoder, self.vae])
            self._cpu_offload = False
            self._vae_offloaded = False

    def _streaming_decode_to_cpu(self) -> bool:
        """Send decoded windows to the host only when the VAE is staged.

        ``create_streaming_decode_session(to_cpu=True)`` copies every decoded
        window to the host, so the quantize and the pinned staging can only run
        on the device when the VAE keeps its rolling buffers resident.
        """
        return self._vae_offloaded

    def _encode_prompt(self, prompt: str) -> dict[str, torch.Tensor | None]:
        with self._component_context(self.text_encoder):
            tokens = self.text_encoder.text2tokens([prompt], data_type="video", max_length=self.args.text_len)
            output = self.text_encoder.encode(tokens, data_type="video", device=self.device, is_uncond=False)
        return {
            "text_states": output.hidden_state.to(dtype=self.target_dtype, device=self.device),
            "text_mask": None
            if output.attention_mask is None
            else output.attention_mask.to(dtype=self.target_dtype, device=self.device),
        }

    def _new_scheduler(self, steps: int):
        scheduler = EulerSolver(shift=5.0, reverse=True, solver="euler")
        scheduler.set_timesteps(steps, device=self.device)
        return scheduler

    def _prepare_vae_decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        latents = latents / self.vae.config.scaling_factor
        if getattr(self.vae.config, "shift_factor", None):
            latents = latents + self.vae.config.shift_factor
        return latents.to(next(self.vae.parameters()).dtype)

    def initialize_ar(self, args: Mapping[str, Any]) -> None:
        self.ar_config = HyNomasARConfig.from_args(args)
        self._ar_state: ARDiffusionKVState | None = None
        self._ar_sessions: dict[str, HyNomasSession] = {}
        self._offline_session: HyNomasSession | None = None
        self._resident_component_id: int | None = None

    def ar_diffusion_kv_cache_spec(self) -> ARDiffusionKVCacheSpec:
        config = self.ar_config
        frame_tokens = (config.height // self.s_ratio // self.patch_size[1]) * (
            config.width // self.s_ratio // self.patch_size[2]
        )
        text_tokens = int(self.args.text_len)
        recent = config.history_mode != "full"
        sampled = config.history_mode in ARCHIVED_HISTORY_MODES
        retained = (
            config.history_latent_frames * frame_tokens
            if recent
            else config.max_latent_frames * frame_tokens + config.max_segments * text_tokens
        )
        if sampled:
            # One text block per represented segment, at most one per selected frame.
            retained += min(config.history_latent_frames, config.max_total_segments) * text_tokens
        pending_frames = min(
            config.max_chunk_latent_frames,
            config.max_total_latent_frames if recent else config.max_latent_frames,
        )
        pending = pending_frames * frame_tokens + text_tokens
        retained_segments = config.history_latent_frames if recent else config.max_latent_frames
        pending_segments = pending_frames if recent else 1
        if sampled or config.enable_undo:
            pending = max(pending, retained)
            pending_segments = max(pending_segments, retained_segments)
        window = int(self.vae.temporal_window_latents)
        decoder_frames = 3 * window + pending_frames
        spatial = (config.height // self.s_ratio) * (config.width // self.s_ratio)
        noise_frames = pending_frames if recent else config.max_latent_frames
        decoder_bytes = spatial * decoder_frames * self.transformer.config.out_channels * 2
        decoder_bytes += config.height * config.width * 3 * 4 * (4 * decoder_frames)
        model_bytes = spatial * noise_frames * self.in_channels * 2
        model_bytes += decoder_bytes * (2 if config.enable_undo else 1)
        if self.decoder_parallel_mode != "none":
            # Reserve space for gathered tensors and tiles awaiting merging.
            ys, xs, tile_h, tile_w = self.vae._tile_grid(config.height // self.s_ratio, config.width // self.s_ratio)
            tile_bytes = 3 * (4 * window) * (tile_h * self.s_ratio) * (tile_w * self.s_ratio) * 2
            model_bytes += (self.sp_size + len(ys) * len(xs)) * tile_bytes
        model_bytes += (
            text_tokens * 3584 * 2 + (config.max_total_latent_frames if recent else config.max_latent_frames) * 512
        )
        return ARDiffusionKVCacheSpec(
            num_layers=self.num_double_blocks,
            num_kv_heads=self.heads_num // self.sp_size,
            head_size=self.hidden_size // self.heads_num,
            tokens_per_frame=frame_tokens,
            frames_per_block=1,
            window_frames=1,
            kv_branches=(ARDiffusionKVBranchSpec("cond", 0),),
            session_capacity=config.session_capacity,
            segmented=ARDiffusionSegmentedKVSpec(
                block_size=256,
                max_retained_tokens=retained,
                max_retained_segments=retained_segments,
                max_pending_tokens=pending,
                max_pending_segments=pending_segments,
                initial_staging_tokens=retained + pending,
            ),
            model_owned_state_bytes_per_session=model_bytes,
        )

    @contextmanager
    def bind_ar_diffusion_state(self, session_id: str, state: ARDiffusionKVState) -> Iterator[None]:
        if self._ar_state is not None or state.session_id != session_id:
            raise RuntimeError("Hy-Nomas AR state binding is nested or has a different session ID.")
        self._ar_state = state
        try:
            yield
        finally:
            self._ar_state = None

    def reset_ar_diffusion_session(self, session_id: str) -> None:
        session = self._ar_sessions.pop(session_id, None)
        if session is not None and session.history_archive is not None:
            session.history_archive.clear()

    def close_ar_diffusion_session(self, session_id: str) -> None:
        self.reset_ar_diffusion_session(session_id)

    @torch.no_grad()
    def undo_last_ar_diffusion_segment(
        self, session_id: str, expected_chunk_index: int, state: ARDiffusionKVState | None
    ) -> int | None:
        if not self.ar_config.enable_undo:
            return None
        session = self._ar_sessions.get(session_id)
        checkpoint = session.undo if session is not None else None
        cache = None
        error = None
        try:
            if (
                state is None
                or session is None
                or checkpoint is None
                or checkpoint.chunk_index != expected_chunk_index
                or session.tick_index != expected_chunk_index + 1
            ):
                raise ValueError("No Hy-Nomas checkpoint for the requested segment.")
            archive = session.history_archive
            if (
                archive is None
                or archive.frames != session.latent_frames
                or len(archive.records) < len(checkpoint.records)
                or any(current is not previous for current, previous in zip(archive.records, checkpoint.records))
            ):
                raise ValueError("Hy-Nomas undo history is no longer available.")
            cache = state.segmented("cond")
            current = set(cache.handles)
            missing = [frame for frame in checkpoint.history_frames if frame.handle not in current]
            restored = (
                cache.stage_replacement(
                    [frame.handle.num_tokens for frame in missing],
                    archived_layers(archived_rows(checkpoint.records, missing), self.num_double_blocks),
                )
                if missing
                else ()
            )
            remap = dict(zip((frame.handle for frame in missing), restored, strict=True))
            frames = [
                replace(frame, handle=remap.get(frame.handle, frame.handle)) for frame in checkpoint.history_frames
            ]
            retained = tuple(frame.handle for frame in frames)
            if restored:
                cache.validate_commit(retain=retained)
            tails = action_tails(frames)
            generator = torch.Generator(device="cpu").set_state(checkpoint.generator_state)
            noise_generator = torch.Generator(device="cpu").set_state(checkpoint.noise_state)
            boundary = None
            if self.sp_size > 1:
                boundary = torch.tensor(
                    [checkpoint.emitted_frames, -checkpoint.emitted_frames],
                    dtype=torch.int64,
                    device=self.device,
                )
        except Exception as exc:
            error = exc
        try:
            self._check_sp_error(error, "undo preparation")
        except Exception as exc:
            if cache is not None:
                cache.rollback()
            logger.debug("Hy-Nomas undo was rejected during preparation: %s", exc)
            return None
        assert cache is not None and checkpoint is not None and session is not None and archive is not None
        if boundary is not None:
            dist.all_reduce(boundary, op=dist.ReduceOp.MIN, group=get_sp_group().device_group)
            if boundary[0].item() != -boundary[1].item():
                cache.rollback()
                return None
        if restored:
            cache.commit(retain=retained)
        else:
            cache.retain(retained)
        archive.records = checkpoint.records
        archive.payload_bytes = checkpoint.archive_bytes
        archive.frames = checkpoint.latent_frames
        session.history_frames = frames
        session.history_mask = checkpoint.history_mask
        session.action_tails = tails
        session.generator = generator
        session.noise_generator = noise_generator
        session.decoder = checkpoint.decoder
        session.latent_frames = checkpoint.latent_frames
        session.segments = checkpoint.segments
        session.emitted_frames = checkpoint.emitted_frames
        session.tick_index = checkpoint.chunk_index
        session.undo = None
        return session.emitted_frames

    def _bound(self) -> ARDiffusionKVState:
        if self._ar_state is None:
            raise RuntimeError("Hy-Nomas streaming and sessions require the ARDiffusionEngine backend.")
        return self._ar_state

    def _session(self) -> HyNomasSession:
        if self._offline_session is not None:
            return self._offline_session
        return self._ar_sessions[self._bound().session_id]

    @torch.no_grad()
    def prepare_encode(self, state: StepRequestState, **kwargs: Any) -> StepRequestState:
        with self._decoder_guard("request preparation"):
            return self._prepare_encode_local(state, **kwargs)

    def _prepare_encode_local(self, state: StepRequestState, **kwargs: Any) -> StepRequestState:
        del kwargs
        bound = self._ar_state
        tick = ARDiffusionTickRequest.from_extra_args(state.sampling.extra_args)
        prompt = tick.prompt if tick is not None and tick.prompt is not None else state.prompt
        request = normalize_request(prompt, state.sampling)
        config = self.ar_config
        if bound is not None and (request.height > config.height or request.width > config.width):
            raise OmniClientError("Hy-Nomas request exceeds ar_height/ar_width; increase the deployment limits.")
        frame_tokens = (request.height // self.s_ratio // self.patch_size[1]) * (
            request.width // self.s_ratio // self.patch_size[2]
        )
        if frame_tokens % self.sp_size:
            raise OmniClientError("Hy-Nomas spatial tokens per frame must be divisible by ulysses_degree.")
        frames = (request.num_frames - 1) // 4 + 1
        recent = bound is not None and config.history_mode != "full"
        total_limit = config.max_total_latent_frames if recent else config.max_latent_frames
        if bound is not None and frames > total_limit:
            raise OmniClientError("Hy-Nomas request exceeds the deployed total latent-frame limit.")
        # Ordinary generation preserves the reference's one denoising block per prompt segment.
        chunks = plan_chunks(request, config.chunk_latent_frames if bound is not None else frames)
        if tick is not None and len(chunks) != 1:
            raise OmniClientError("An AR-Diffusion tick must fit one Hy-Nomas chunk and contain one prompt segment.")
        extra = state.sampling.extra_args
        persistent = tick is not None or "session_id" in extra
        if bound is None and extra.keys() & {"session_id", "ar_diffusion_tick", "reset", "close_session"}:
            raise OmniClientError("Hy-Nomas session requests require the ARDiffusionEngine backend.")
        if persistent and not state.extra.get("hy_nomas_request_mode"):
            raise OmniClientError(
                "Persistent Hy-Nomas ticks require step_execution=false; live streams own one request."
            )
        finish = not persistent or (tick.close_session if tick is not None else extra.get("close_session", False))
        if bound is not None and not persistent:
            bound.reset()
            self.reset_ar_diffusion_session(bound.session_id)
        session = self._ar_sessions.get(bound.session_id) if bound is not None else None
        if session is None:
            generator = torch.Generator(device="cpu").manual_seed(request.seed)
            noise = torch.randn(
                (
                    1,
                    self.in_channels,
                    0 if recent else (config.max_latent_frames if bound is not None else frames),
                    request.height // self.s_ratio,
                    request.width // self.s_ratio,
                ),
                generator=generator,
                dtype=self.target_dtype,
            ).to(self.device)
            session = HyNomasSession(
                request.height,
                request.width,
                request.seed,
                noise,
                generator,
                # A staged VAE has no resident budget for the decoder's rolling
                # buffers; a resident VAE keeps the decode on the device so the
                # quantize and the transfer stay uint8.
                self.vae.create_streaming_decode_session(to_cpu=self._streaming_decode_to_cpu(), _synchronize=False)
                if bound is not None
                else None,
                _as_versioned_tensor(torch.empty((1, 0), dtype=torch.bool, device=self.device)),
            )
            if recent:
                session.noise_generator = torch.Generator(device="cpu").manual_seed(request.seed)
                session.generator = torch.Generator(device="cpu").manual_seed(request.seed ^ 0x4E4F4D4153)
                if config.history_archive_max_bytes:
                    session.history_archive = HyNomasHistoryArchive(
                        max_bytes=config.history_archive_max_bytes,
                        max_frames=config.history_archive_max_frames,
                    )
            if bound is not None:
                self._ar_sessions[bound.session_id] = session
            else:
                capacity = frames * frame_tokens + len(request.prompts) * int(self.args.text_len)
                shape = (1, capacity, self.heads_num // self.sp_size, self.hidden_size // self.heads_num)
                session.offline_cache = [
                    {name: torch.empty(shape, dtype=self.target_dtype, device=self.device) for name in ("k", "v")}
                    for _ in range(self.num_double_blocks)
                ]
                self._offline_session = session
        if (session.height, session.width, session.seed) != (request.height, request.width, request.seed):
            raise OmniClientError("A Hy-Nomas continuation must keep its height, width and seed; reset to change them.")
        if bound is not None and session.latent_frames + frames > total_limit:
            raise OmniClientError("Hy-Nomas session exceeds its total latent-frame limit; close or reset the session.")
        if tick is not None and (
            bound is None or tick.session_id != bound.session_id or tick.chunk_index != session.tick_index
        ):
            raise OmniClientError("Hy-Nomas tick session/chunk_index does not match its persistent state.")
        if tick is not None:
            for control in tick.controls:
                if control.track != "camera" or control.schema != "hy_nomas.camera.v1":
                    raise OmniClientError("Hy-Nomas accepts only camera controls with schema hy_nomas.camera.v1.")
                validate_camera_payload(control.data)
                state.extra["hy_nomas_camera_override"] = control.data["camera_trajectory"]
        state.extra.update(
            hy_nomas_request=request,
            hy_nomas_chunks=chunks,
            hy_nomas_tick=tick,
            hy_nomas_finish=finish,
            hy_nomas_request_latent_start=session.latent_frames,
            hy_nomas_segment_key=None,
        )
        state.total_chunks = len(chunks)
        state.chunk_index = state.step_index = state.step_in_chunk = 0
        state.chunk_num_steps = request.steps
        state.do_true_cfg = False
        return state

    def peek_chunk_media(self, state: StepRequestState) -> ChunkMediaSpec:
        chunk = state.extra["hy_nomas_chunks"][state.chunk_index]
        return ChunkMediaSpec(num_media_frames=chunk.pixel_frames, fps=24.0, num_latent_frames=chunk.end - chunk.start)

    @torch.no_grad()
    def prepare_next_chunk(self, state: StepRequestState) -> None:
        session = self._session()
        request = state.extra["hy_nomas_request"]
        chunk = state.extra["hy_nomas_chunks"][state.chunk_index]
        tick = state.extra["hy_nomas_tick"]
        if self.ar_config.enable_undo and tick is not None and not tick.close_session:
            error = None
            try:
                archive = session.history_archive
                assert archive is not None and session.noise_generator is not None
                state.extra["hy_nomas_undo"] = HyNomasUndoCheckpoint(
                    chunk_index=session.tick_index,
                    latent_frames=session.latent_frames,
                    segments=session.segments,
                    emitted_frames=session.emitted_frames,
                    decoder=session.decoder.fork(),
                    generator_state=session.generator.get_state(),
                    noise_state=session.noise_generator.get_state(),
                    history_mask=session.history_mask,
                    history_frames=tuple(session.history_frames),
                    records=archive.records,
                    archive_bytes=archive.payload_bytes,
                )
            except Exception as exc:
                error = exc
            self._check_sp_error(error, "undo checkpoint")
        text = state.extra.get("hy_nomas_prompt_override", request.prompts[chunk.segment])
        segment_key = (chunk.segment, state.extra.get("hy_nomas_prompt_version", 0))
        first = segment_key != state.extra["hy_nomas_segment_key"]
        if first:
            segment_limit = (
                self.ar_config.max_total_segments
                if self.ar_config.history_mode != "full"
                else self.ar_config.max_segments
            )
            if self._ar_state is not None and session.segments >= segment_limit:
                raise OmniClientError("Hy-Nomas session exceeds its total segment limit; close or reset the session.")
            encoded = self._encode_prompt(text)
            state.prompt_embeds = encoded["text_states"]
            # The reference owns padding and action-token coordinates. The
            # generic batcher must not trim that conditioning to mask.sum().
            state.prompt_embeds_mask = None
            state.extra["hy_nomas_text_mask"] = _as_versioned_tensor(encoded["text_mask"])
            state.txt_seq_lens = [int(state.prompt_embeds.shape[1])]
            if state.txt_seq_lens[0] > int(self.args.text_len):
                raise OmniClientError("Hy-Nomas prompt exceeds the deployed text token limit.")
            prompt_session = state.interaction_sessions.setdefault("prompt", HyNomasInteractionSession())
            assert isinstance(prompt_session, HyNomasInteractionSession)
            with prompt_session.lock:
                prompt_session.version += 1
            session.segments += 1
            state.extra["hy_nomas_segment_key"] = segment_key
            state.extra["hy_nomas_segment_id"] = session.segments
        offsets = windows = None
        if first:
            segment_start = chunk.start
            segment_end = (request.num_frames - 1) // 4 + 1
            if chunk.segment + 1 < len(request.prompts):
                segment_end = request.boundaries[chunk.segment + 1] // 4
            action_start, offsets, windows = action_conditioning(
                text, self.text_encoder, int(self.args.text_len), segment_end - segment_start
            )
            state.extra["hy_nomas_action_start"] = action_start
        state.extra["hy_nomas_intra_offsets"] = [offsets] if offsets is not None and windows is not None else None
        state.extra["hy_nomas_intra_windows"] = windows
        state.extra["hy_nomas_cache_text"] = first or (
            self.ar_config.history_mode == "recent"
            and session.noise_generator is not None
            and not any(frame.text_tokens and frame.segment == session.segments for frame in session.history_frames)
        )
        start = state.extra["hy_nomas_request_latent_start"] + chunk.start
        end = start + chunk.end - chunk.start
        if session.noise_generator is None:
            state.latents = session.noise[:, : self.transformer.config.out_channels, start:end].clone()
        else:
            noise = torch.cat(
                [
                    torch.randn(
                        (1, self.in_channels, 1, request.height // self.s_ratio, request.width // self.s_ratio),
                        generator=session.noise_generator,
                        dtype=self.target_dtype,
                    )
                    for _ in range(end - start)
                ],
                dim=2,
            )
            state.latents = noise[:, : self.transformer.config.out_channels].to(self.device)
        state.scheduler = self._new_scheduler(request.steps)
        state.timesteps = state.scheduler.timesteps
        state.step_index = state.step_in_chunk = 0
        camera = state.extra.get("hy_nomas_camera_override", request.camera_trajectory)
        overridden = "hy_nomas_camera_override" in state.extra
        camera_key = (camera, overridden)
        if state.extra.get("hy_nomas_camera_key") != camera_key:
            origin = chunk.start if overridden else 0
            with self._component_context(self.transformer):
                state.extra["hy_nomas_camera_full"] = prepare_camera(
                    self.transformer,
                    self.args,
                    camera,
                    num_frames=request.num_frames - 4 * origin,
                    latent_h=request.height // self.s_ratio,
                    latent_w=request.width // self.s_ratio,
                    boundaries=None if overridden else request.boundaries,
                    device=self.device,
                )
            state.extra["hy_nomas_camera_key"] = camera_key
            state.extra["hy_nomas_camera_origin"] = origin
        origin = state.extra["hy_nomas_camera_origin"]
        full_camera = state.extra["hy_nomas_camera_full"]
        state.extra["hy_nomas_camera"] = (
            None if full_camera is None else full_camera[:, chunk.start - origin : chunk.end - origin]
        )
        camera_off = (
            full_camera is not None
            and not overridden
            and request.segment_has_camera is not None
            and not request.segment_has_camera[chunk.segment]
        )
        state.extra["hy_nomas_camera_mask"] = (
            torch.zeros(1, dtype=torch.bool, device=self.device) if camera_off else None
        )
        state.extra["hy_nomas_chunk_masks"] = None

    def _forward_chunk(
        self, state: StepRequestState, latents: torch.Tensor, timestep: torch.Tensor, *, commit: bool
    ) -> torch.Tensor:
        session = self._session()
        cache = self._ar_state.segmented("cond") if self._ar_state is not None else None
        if state.prompt_embeds is None:
            raise RuntimeError("Hy-Nomas requires encoded text before a DiT forward.")
        first = state.extra["hy_nomas_cache_text"]
        image_tokens = (
            (latents.shape[2] // self.patch_size[0])
            * (latents.shape[3] // self.patch_size[1])
            * (latents.shape[4] // self.patch_size[2])
        )
        current_tokens = image_tokens + (state.prompt_embeds.shape[1] if first else 0)
        history = session.history_mask.shape[1]
        if cache is not None:
            if cache.history_tokens != history:
                raise RuntimeError("Hy-Nomas KV history and text visibility mask disagree.")
            condition_tokens = state.prompt_embeds.shape[1] if commit and not first else 0
            cache.prepare_layer_views(current_tokens, condition_tokens)
            views = None
        else:
            if session.offline_cache is None:
                raise RuntimeError("Hy-Nomas offline KV cache is not initialized.")
            views = [
                {name: tensor[:, : history + current_tokens] for name, tensor in layer.items()}
                for layer in session.offline_cache
            ]
        mask, mask_list = state.extra.get("hy_nomas_chunk_masks") or (None, None)
        if (
            mask is None
            or mask_list is None
            or mask.shape != (1, history + current_tokens)
            or mask.device != self.device
            or len(mask_list) != self.num_double_blocks
            or any(item is not mask for item in mask_list)
        ):
            mask = _as_versioned_tensor(
                torch.cat(
                    (session.history_mask, torch.zeros((1, current_tokens), device=self.device, dtype=torch.bool)), 1
                )
            )
            for segment, start, end in session.action_tails:
                if segment != state.extra["hy_nomas_segment_id"]:
                    mask[:, start:end] = False
            mask_list = [mask] * self.num_double_blocks
            state.extra["hy_nomas_chunk_masks"] = (mask, mask_list)
        if latents.shape[1] < self.in_channels:
            latents = torch.cat(
                (
                    latents,
                    latents.new_zeros((latents.shape[0], self.in_channels - latents.shape[1], *latents.shape[2:])),
                ),
                1,
            )
        pending = ()
        error = None
        recent = cache is not None and self.ar_config.history_mode == "recent"
        sampled = cache is not None and self.ar_config.history_mode in ARCHIVED_HISTORY_MODES
        if commit and cache is not None:
            lengths = (
                [image_tokens // latents.shape[2]] * (latents.shape[2] - 1)
                + [image_tokens // latents.shape[2] + (state.prompt_embeds.shape[1] if first else 0)]
                if recent
                else [current_tokens]
            )
            try:
                pending = cache.begin_commit(lengths)
            except Exception as exc:
                error = exc
            try:
                self._check_sp_error(error, "KV allocation")
            except BaseException:
                state.extra["hy_nomas_chunk_masks"] = None
                cache.rollback()
                raise
        try:
            with (
                self._component_context(self.transformer),
                torch.autocast(
                    device_type=self.device.type, dtype=self.target_dtype, enabled=self.device.type == "cuda"
                ),
            ):
                prediction, written = self.transformer.forward_with_cache(
                    hidden_states=latents,
                    timestep=timestep,
                    text_states=state.prompt_embeds,
                    text_mask=state.extra["hy_nomas_text_mask"],
                    kv_cache_list=views,
                    cache_valid_len=history,
                    update_cache=commit,
                    global_frame_counter=session.latent_frames,
                    guidance=None,
                    cache_txt=first,
                    cache_mask_list=mask_list,
                    camera_embedding=state.extra["hy_nomas_camera"],
                    camera_has_mask=state.extra["hy_nomas_camera_mask"],
                    intra_seg_txt_offsets=state.extra["hy_nomas_intra_offsets"],
                    intra_seg_vid_windows=state.extra["hy_nomas_intra_windows"],
                    camera_rope_time_offset=0,
                    kv_cache_state=cache,
                )
            if commit:
                if cache is not None:
                    error = None
                    retained = (*cache.handles, *pending)
                    frames = session.history_frames
                    cut = 0
                    try:
                        if written != current_tokens:
                            raise RuntimeError("Hy-Nomas clean forward wrote an unexpected KV token count.")
                        if recent:
                            text_tokens = state.prompt_embeds.shape[1] if first else 0
                            frames = [
                                *frames,
                                *[
                                    HyNomasHistoryFrame(
                                        handle,
                                        session.latent_frames + index,
                                        state.extra["hy_nomas_segment_id"],
                                        text_tokens if index == len(pending) - 1 else 0,
                                        state.extra["hy_nomas_action_start"] if index == len(pending) - 1 else -1,
                                    )
                                    for index, handle in enumerate(pending)
                                ],
                            ]
                            budget = self.ar_config.history_latent_frames * (image_tokens // latents.shape[2])
                            frames, cut = recent_history(frames, budget)
                            retained = tuple(frame.handle for frame in frames)
                        for layer in range(self.num_double_blocks):
                            cache.stage(layer)
                        if not sampled:
                            cache.validate_commit(retain=retained)
                        if session.history_archive is not None:
                            session.history_archive.stage(
                                cache.pending_layer_views(),
                                mask[:, history:],
                                frame_start=session.latent_frames,
                                frame_count=latents.shape[2],
                                tokens_per_frame=image_tokens // latents.shape[2],
                                segment=state.extra["hy_nomas_segment_id"],
                                text_tokens=state.prompt_embeds.shape[1] if first else 0,
                                action_start=state.extra["hy_nomas_action_start"] if first else -1,
                            )
                        if sampled:
                            assert session.history_archive is not None
                            positions = history_frame_indices(
                                session.latent_frames + latents.shape[2],
                                self.ar_config.history_latent_frames,
                                self.ar_config.history_mode,
                                gamma=self.ar_config.history_temporal_gamma,
                            )
                            selected = select_history(session.history_archive.staged_records, positions)
                            rebuilt_mask = selected_mask(selected).to(self.device)
                            # The archive owns the clean chunk now. Reuse its unpublished
                            # pages for the replacement, without releasing committed history.
                            cache.rollback()
                            retained = cache.stage_replacement(
                                [frame.num_tokens for frame in selected],
                                selected_layers(selected, self.num_double_blocks),
                            )
                            frames = [
                                HyNomasHistoryFrame(
                                    handle,
                                    frame.position,
                                    frame.video.segment,
                                    frame.text_tokens,
                                    frame.text.action_start if frame.text else -1,
                                )
                                for handle, frame in zip(retained, selected)
                            ]
                    except Exception as exc:
                        error = exc
                    self._check_sp_error(error, "KV staging")
                    cache.commit(retain=retained)
                    if session.history_archive is not None:
                        session.history_archive.publish()
                    if recent or sampled:
                        session.history_frames = frames
                        session.history_mask = _as_versioned_tensor(
                            rebuilt_mask
                            if sampled
                            else torch.cat((session.history_mask, mask[:, history:]), 1)[:, cut:].clone()
                        )
                        session.action_tails = action_tails(frames)
                elif written != current_tokens:
                    raise RuntimeError("Hy-Nomas clean forward wrote an unexpected KV token count.")
                if not recent and not sampled:
                    session.history_mask = _as_versioned_tensor(
                        torch.cat((session.history_mask, mask[:, history:].clone()), 1)
                    )
                action_start = state.extra["hy_nomas_action_start"]
                if (
                    not recent
                    and not sampled
                    and first
                    and action_start is not None
                    and 0 <= action_start < state.prompt_embeds.shape[1]
                ):
                    session.action_tails.append(
                        (
                            state.extra["hy_nomas_segment_id"],
                            history + image_tokens + action_start,
                            history + current_tokens,
                        )
                    )
                state.extra["hy_nomas_chunk_masks"] = None
            return prediction
        except BaseException:
            if commit:
                state.extra["hy_nomas_chunk_masks"] = None
                if cache is not None:
                    cache.rollback()
                    if session.history_archive is not None:
                        session.history_archive.rollback()
            raise

    def _check_sp_error(self, error: Exception | None, operation: str) -> None:
        if self.sp_size > 1:
            failed = self._sp_error_status
            if failed is None:
                raise RuntimeError("Hy-Nomas SP error status is not initialized")
            failed.fill_(int(error is not None))
            if get_sp_group().all_reduce(failed).item() and error is None:
                error = RuntimeError(f"Hy-Nomas {operation} failed on another SP rank.")
        if error is not None:
            raise error

    @contextmanager
    def _decoder_guard(self, operation: str) -> Iterator[None]:
        if self.decoder_parallel_mode == "none":
            yield
            return
        error = None
        try:
            yield
        except Exception as exc:
            error = exc
        self._check_sp_error(error, operation)

    def _decoder_is_output_rank(self) -> bool:
        return self.decoder_parallel_mode == "none" or get_sp_group().ulysses_rank == 0

    @torch.no_grad()
    def denoise_step(
        self, input_batch: Any, *, states: Sequence[StepRequestState] | None = None, **kwargs: Any
    ) -> torch.Tensor:
        del input_batch, kwargs
        if states is None or len(states) != 1:
            raise ValueError("Hy-Nomas step execution supports one request at a time.")
        state = states[0]
        if state.latents is None or state.scheduler is None:
            raise RuntimeError("Hy-Nomas prepare_next_chunk must precede denoise_step.")
        self.transformer._sparse_step_index = state.step_in_chunk
        return self._forward_chunk(
            state, state.latents, state.scheduler.timesteps[state.step_in_chunk].expand(1), commit=False
        )

    def step_scheduler(self, state: StepRequestState, noise_pred: torch.Tensor, **kwargs: Any) -> None:
        del kwargs
        if state.scheduler is None or state.latents is None:
            raise RuntimeError("Hy-Nomas prepare_next_chunk must precede step_scheduler.")
        state.latents = state.scheduler.step(
            model_output=noise_pred,
            timestep=state.scheduler.timesteps[state.step_in_chunk],
            sample=state.latents,
            return_dict=False,
        )[0].to(self.target_dtype)
        state.step_in_chunk += 1
        state.step_index += 1

    @staticmethod
    def _to_host(frames: torch.Tensor) -> np.ndarray:
        """Return one quantized chunk as HWC uint8, staged through pinned memory.

        A blocking ``.cpu()`` into pageable memory runs at roughly 2 GB/s.
        Copying into a freshly allocated pinned buffer with a recorded event
        reaches PCIe speed, and allocating per chunk leaves the returned array
        the sole owner, so no lease or reuse protocol is needed.
        """
        if frames.device.type != "cuda":
            return frames.cpu().numpy()
        host = torch.empty(frames.shape, dtype=frames.dtype, pin_memory=True)
        host.copy_(frames, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        done.synchronize()
        return host.numpy()

    def _decode_chunk(
        self, session: HyNomasSession, latents: torch.Tensor, *, pixel_frames: int, finish: bool
    ) -> np.ndarray:
        error = None
        video = None
        try:
            with ExitStack() as stack:
                with self._decoder_guard("PixelUMM preparation"):
                    stack.enter_context(self._component_context(self.vae))
                    if (
                        self.decoder_parallel_mode != "none"
                        and session.decoder.committed_pixel_frames != session.emitted_frames
                    ):
                        raise RuntimeError("Hy-Nomas decoder and session frame positions disagree.")
                    session.decoder.final_segment = finish
                    decode_latents = self._prepare_vae_decode_latents(latents)
                with self._decoder_guard("PixelUMM push"):
                    pixels = session.decoder.push(decode_latents, pixel_frames=pixel_frames)
                if finish:
                    with self._decoder_guard("PixelUMM finish"):
                        tail = session.decoder.finish()
                        if tail.numel():
                            pixels = torch.cat((pixels, tail), 2) if pixels.numel() else tail
            if pixels.numel():
                pixels = (pixels * 0.5 + 0.5).clamp(0, 1)
                frames = pixels[0].permute(1, 2, 3, 0).float().mul(255).round().to(torch.uint8).contiguous()
                video = self._to_host(frames)
            else:
                video = np.empty((0, session.height, session.width, 3), dtype=np.uint8)
            if self.decoder_parallel_mode != "none":
                committed = session.decoder.committed_pixel_frames - session.emitted_frames
                expected = committed if self._decoder_is_output_rank() else 0
                if committed < 0 or len(video) != expected:
                    raise RuntimeError("Hy-Nomas decoder output does not match its committed frame positions.")
        except Exception as exc:
            error = exc
        self._check_sp_error(error, "PixelUMM decoding")
        assert video is not None
        return video

    @torch.no_grad()
    def post_decode(self, state: StepRequestState, **kwargs: Any) -> DiffusionOutput:
        del kwargs
        if state.latents is None or not state.chunk_denoise_completed:
            raise RuntimeError("Hy-Nomas must complete every denoising step before committing a chunk.")
        session = self._session()
        chunk = state.extra["hy_nomas_chunks"][state.chunk_index]
        cache_latents = state.latents
        sigma = self.cache_noise_sigma
        if sigma:
            epsilon = torch.randn(cache_latents.shape, generator=session.generator, dtype=cache_latents.dtype).to(
                self.device
            )
            cache_latents = ((1 - sigma) * cache_latents.float() + sigma * epsilon.float()).to(cache_latents.dtype)
        self._forward_chunk(
            state,
            cache_latents,
            torch.full((1,), sigma * 1000, dtype=torch.float32, device=self.device),
            commit=True,
        )
        session.latent_frames += chunk.end - chunk.start
        frame_start = session.emitted_frames
        completed = state.chunk_index
        state.chunk_index += 1
        if self._ar_state is None:
            return DiffusionOutput(output=state.latents, finished=state.request_denoise_completed)
        video = self._decode_chunk(
            session,
            state.latents,
            pixel_frames=chunk.pixel_frames,
            finish=state.request_denoise_completed and state.extra["hy_nomas_finish"],
        )
        if self.decoder_parallel_mode != "none":
            session.emitted_frames = session.decoder.committed_pixel_frames
        else:
            session.emitted_frames += len(video)
        tick = state.extra["hy_nomas_tick"]
        identity = (
            ARDiffusionChunkMetadata.from_tick(tick)
            if tick is not None
            else ARDiffusionChunkMetadata(
                session_id=self._bound().session_id,
                request_id=state.request_id,
                chunk_index=completed,
            )
        )
        if state.request_denoise_completed:
            session.tick_index += 1
            session.undo = state.extra.get("hy_nomas_undo")
        return DiffusionOutput(
            output={
                "payload": {"video": video},
                "metadata": {
                    "video": {"fps": 24.0},
                    "ar_diffusion": identity.to_dict(),
                    "stream": {
                        "frame_start": frame_start,
                        "generated_raw_frames": session.latent_frames * 4,
                        "generated_frames": session.decoder.available_pixel_frames,
                        "withheld_frames": session.decoder.available_pixel_frames - session.emitted_frames,
                    },
                    "hy_nomas": {
                        "frame_start": frame_start,
                        "num_frames": len(video),
                        "generated_frames": session.decoder.available_pixel_frames,
                        "withheld_frames": session.decoder.available_pixel_frames - session.emitted_frames,
                        "latent_position": session.latent_frames,
                        "segments": session.segments,
                        "history_tokens": session.history_mask.shape[1],
                        "history_mode": self.ar_config.history_mode,
                        "archive_payload_bytes": session.history_archive.payload_bytes
                        if session.history_archive
                        else 0,
                        "archive_latent_frames": session.history_archive.frames if session.history_archive else 0,
                        "sampling_version": "incremental_v1" if session.noise_generator is not None else "legacy_v1",
                    },
                },
            },
            chunk_index=completed,
            total_chunks=state.total_chunks,
            finished=state.request_denoise_completed,
        )

    @torch.no_grad()
    def forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        if request.num_reqs != 1:
            raise ValueError("Hy-Nomas processes one request at a time.")
        req = request.requests[0]
        state = StepRequestState(request_id=req.request_id, sampling=req.sampling_params, prompt=req.prompt)
        state.extra["hy_nomas_request_mode"] = True
        try:
            self.prepare_encode(state)
            chunks = []
            frame_start = self._session().emitted_frames
            while not state.request_denoise_completed:
                self.prepare_next_chunk(state)
                assert state.chunk_num_steps is not None
                with self._component_context(self.transformer):
                    for _ in range(state.chunk_num_steps):
                        self.step_scheduler(state, self.denoise_step(None, states=[state]))
                    output = self.post_decode(state)
                chunks.append(output.output["payload"]["video"] if self._ar_state is not None else output.output)
            if self._ar_state is not None:
                output.output["payload"]["video"] = np.concatenate(chunks, axis=0)
                output.output["metadata"]["hy_nomas"].update(
                    frame_start=frame_start, num_frames=len(output.output["payload"]["video"])
                )
                output.output["metadata"]["stream"]["frame_start"] = frame_start
                return output
            inputs = state.extra["hy_nomas_request"]
            error = None
            result = None
            try:
                with self._decoder_guard("offline PixelUMM residency"):
                    with ExitStack() as stack:
                        with self._decoder_guard("offline PixelUMM preparation"):
                            stack.enter_context(self._component_context(self.vae))
                            decode_latents = self._prepare_vae_decode_latents(torch.cat(chunks, dim=2))
                        with self._decoder_guard("offline PixelUMM decode"):
                            video = self.vae.decode(decode_latents).sample
                with self._decoder_guard("offline PixelUMM output"):
                    if self._decoder_is_output_rank():
                        video = (video[:, :, : inputs.num_frames] * 0.5 + 0.5).clamp(0, 1)
                        expected = (1, 3, inputs.num_frames, inputs.height, inputs.width)
                        if tuple(video.shape) != expected:
                            raise RuntimeError(
                                f"Hy-Nomas returned video shape {tuple(video.shape)}; expected {expected}."
                            )
                        result = DiffusionOutput(
                            media=DiffusionMediaOutput(
                                video=VideoMediaOutput(
                                    tensor=video,
                                    spec=VideoTensorSpec(
                                        layout=VideoTensorLayout.BCTHW,
                                        encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                                        value_range=VideoValueRange.ZERO_TO_ONE,
                                    ),
                                )
                            )
                        )
                    else:
                        result = DiffusionOutput()
            except Exception as exc:
                error = exc
            if self.decoder_parallel_mode != "none":
                self._check_sp_error(error, "offline PixelUMM decoding")
            elif error is not None:
                raise error
            assert result is not None
            return result
        finally:
            if self._ar_state is None:
                self._offline_session = None
                self.transformer.clear_attention_cache()
