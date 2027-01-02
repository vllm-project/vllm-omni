# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native video/audio decoder stage with explicit unified weight ownership."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import ClassVar

import torch
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.models.interface import SupportAudioOutput, SupportsComponentDiscovery
from vllm_omni.diffusion.offloader.config import offload_streams_blocks
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan
from vllm_omni.diffusion.profiler.diffusion_pipeline_profiler import DiffusionPipelineProfilerMixin
from vllm_omni.diffusion.weight_management.components import using_unified_weights
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific
from vllm_omni.model_executor.models.minimax_h3.checkpoint import resolve_minimax_h3_partition

from .latent_cache import trim_decoded_overlap
from .lightvae import resolve_h3_lightvae_decoder_path
from .pipeline_minimax_h3 import (
    MiniMaxH3Pipeline,
    _MiniMaxH3EncodedOutput,
    _prepare_minimax_h3_video_output,
    get_minimax_h3_post_process_func,
)
from .unified_build import declare_native_components, validate_native_profile
from .vae import MiniMaxH3AudioVAE, MiniMaxH3VideoVAE, resolve_minimax_h3_vae_build_fp32
from .vae_mxfp8 import supports_h3_vae_mxfp8_cpu_load

logger = init_logger(__name__)


def resolve_minimax_h3_decoder_model_path(
    model: str,
    revision: str | None,
    task_type: str | None,
) -> str:
    partition = resolve_minimax_h3_partition(model, task_type, auto_partition="fl2va")
    subdir = "Ref2VA" if partition == "ref2va" else "FL2VA"
    path = Path(model)
    if path.is_dir():
        if path.name in {"FL2VA", "Ref2VA"}:
            path = path.parent
        return str(path / subdir)
    # Decoder-only deployment downloads native VAE assets, without DiT or text weights.
    snapshot = download_weights_from_hf_specific(
        model_name_or_path=model,
        cache_dir=None,
        allow_patterns=[f"{subdir}/video_vae/**", f"{subdir}/audio_vae/**"],
        revision=revision,
        require_all=True,
    )
    return str(Path(snapshot) / subdir)


class MiniMaxH3DecoderPipeline(
    nn.Module, DiffusionPipelineProfilerMixin, SupportAudioOutput, SupportsComponentDiscovery
):
    """Decode stage handoff latents with the released native codecs."""

    supports_step_execution: ClassVar[bool] = False
    supports_cpu_load_with_online_quantization = staticmethod(supports_h3_vae_mxfp8_cpu_load)
    dummy_run_num_frames: ClassVar[int] = 0
    _dit_modules: ClassVar[list[str]] = []
    _encoder_modules: ClassVar[list[str]] = []
    _vae_modules: ClassVar[list[str]] = ["video_vae", "audio_vae"]
    _PROFILER_TARGETS: ClassVar[list[str]] = [
        "decode",
        "video_vae.decode_latent",
        "_decode_video_to_mp4",
        "audio_vae.decode_latent",
    ]

    # Reuse decoding behavior to preserve regular and chunked MP4 output contracts.
    decode = MiniMaxH3Pipeline.decode
    decode_to_mp4 = MiniMaxH3Pipeline.decode_to_mp4
    _decode_video_to_mp4 = MiniMaxH3Pipeline._decode_video_to_mp4
    _component_on_device = MiniMaxH3Pipeline._component_on_device

    def _uses_manual_component_offload(self, component: nn.Module) -> bool:
        return self.component_offload or MiniMaxH3Pipeline._uses_manual_component_offload(self, component)

    _offload_model_cpu_stage_output = MiniMaxH3Pipeline._offload_model_cpu_stage_output
    _release_stage_cache = MiniMaxH3Pipeline._release_stage_cache
    _is_output_owner_rank = staticmethod(MiniMaxH3Pipeline._is_output_owner_rank)

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        """Construct only decoder halves and register their selected sources."""
        del prefix
        super().__init__()
        additional_config = od_config.additional_config or {}
        offline_cfg = additional_config.get("offline_quantization")
        components = offline_cfg.get("components") if isinstance(offline_cfg, Mapping) else None
        if isinstance(components, Mapping) and ({"video_vae", "audio_vae"} & components.keys()):
            raise ValueError("offline H3 VAE overrides require the complete MiniMaxH3Pipeline")
        self.od_config = od_config
        self._unified_weights = using_unified_weights()
        validate_native_profile(od_config, decoder=True)
        self.parallel_config = od_config.parallel_config
        self.device = get_local_device()
        model_path = Path(
            resolve_minimax_h3_decoder_model_path(str(od_config.model), od_config.revision, od_config.task_type)
        )
        quantization_config = od_config.quantization_config
        self.component_offload = "vae" in (od_config.additional_config or {}).get("_h3_staged_components", ())
        load_device = torch.device("cpu") if self.component_offload else self.device
        if (
            quantization_config is not None
            and od_config.diffusion_offload_config is None
            and offload_streams_blocks(od_config)
            and self.supports_cpu_load_with_online_quantization(quantization_config, self.device)
        ):
            load_device = torch.device("cpu")
            self._offload_plan = OffloadPlan(on_demand_component_paths=frozenset({"video_vae"}))
        vae_build_fp32 = resolve_minimax_h3_vae_build_fp32(od_config.additional_config)
        if vae_build_fp32:
            logger.info("MiniMax H3 VAE numerics: build_fp32=True")
        self.video_vae = MiniMaxH3VideoVAE(
            str(model_path / "video_vae"),
            device=self.device,
            load_device=load_device,
            pin_memory=od_config.pin_cpu_memory,
            decode_only=True,
            trust_remote_code=od_config.trust_remote_code,
            lightvae_decoder_path=resolve_h3_lightvae_decoder_path(additional_config),
            stack_decode_tiles=od_config.vae_stack_tiles,
            quantization_config=quantization_config,
            build_fp32=vae_build_fp32,
        )
        self.audio_vae = MiniMaxH3AudioVAE(
            str(model_path / "audio_vae"),
            device=self.device,
            load_device=torch.device("cpu") if self.component_offload else self.device,
            pin_memory=od_config.pin_cpu_memory,
            decode_only=True,
            trust_remote_code=od_config.trust_remote_code,
            additional_config=od_config.additional_config,
            build_fp32=vae_build_fp32,
        )
        self.vae = self.video_vae
        self.weights_sources = []
        declare_native_components(self)
        self.setup_diffusion_pipeline_profiler(
            enable_diffusion_pipeline_profiler=od_config.enable_diffusion_pipeline_profiler
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Leave unified writes to declarations; retain legacy constructor credit."""
        # Both VAEs are loaded from native checkpoints in the constructor.
        del weights
        if getattr(self, "_unified_weights", False):
            return set()
        return {name for name, _ in self.named_parameters()}

    @torch.no_grad()
    def forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        """Decode paired stage latents and release storage between outputs."""
        if len(request.prompts) != 1:
            raise OmniClientError("MiniMax H3 decoder supports one request at a time")
        payload = request.prompts[0]["additional_information"]["minimax_h3_decode"]
        self._release_stage_outputs = len(payload["video_latents"]) > 1
        videos, audios = [], []
        frame_counts = []
        for video_latent, audio_latent in zip(payload["video_latents"], payload["audio_latents"], strict=True):
            video_latent = video_latent.to(self.device)
            audio_latent = audio_latent.to(self.device)
            if payload["preencode_mp4"]:
                videos.append(
                    self.decode_to_mp4(
                        video_latent,
                        audio_latent,
                        height=payload["height"],
                        width=payload["width"],
                        video_codec_options=payload["video_codec_options"],
                        batch_frames=payload["preencode_batch_frames"],
                        frame_counts=frame_counts,
                        trim=payload.get("trim"),
                    )
                )
                audios.append(None)
            else:
                video, audio = self.decode(video_latent, audio_latent, height=payload["height"], width=payload["width"])
                if payload.get("trim") is not None:
                    # A continuation's hidden overlap was decoded only as causal context.
                    video, audio = trim_decoded_overlap(video, audio, **payload["trim"])
                video = self._offload_model_cpu_stage_output(_prepare_minimax_h3_video_output(video))
                videos.append(video)
                audios.append(audio)
                del video
                self._release_stage_cache()
            del video_latent, audio_latent
        if isinstance(videos[0], bytes):
            video = videos[0] if len(videos) == 1 else videos
            audio = None
        else:
            video = videos[0] if len(videos) == 1 else torch.cat(videos, dim=0)
            audio = audios[0] if len(audios) == 1 else torch.cat(audios, dim=0)
        return DiffusionOutput(
            output=(
                _MiniMaxH3EncodedOutput(video=video, frame_counts=frame_counts) if frame_counts else (video, audio)
            ),
            post_process_func=get_minimax_h3_post_process_func(self.od_config),
            stage_durations=(self.stage_durations if hasattr(self, "_stage_durations") else {}),
        )
