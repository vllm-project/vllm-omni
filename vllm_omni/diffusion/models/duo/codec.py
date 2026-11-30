# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Decode each five-video-latent Duo block with native boundary padding."""

from dataclasses import dataclass

import torch
from torch import nn

from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.model_executor.models.duo.duplex.av_output import encode_av_chunk, sample_boundary
from vllm_omni.platforms import current_omni_platform

from .condition import RealizationConditionTicket
from .exact_video import DuoExactVideoDecoder
from .vae_bridge import cache_bf16_decoder_weights, load_codec


@dataclass(frozen=True)
class DuoCodecBlock:
    session_id: str
    fence: int
    block: int
    video: torch.Tensor  # normalized [24,video_codes,H/16,W/16]
    audio: torch.Tensor  # normalized [2,32,audio_codes]
    final: bool = False
    tenant: str = "local"


def validate_codec_block(c):
    if not isinstance(c, DuoCodecBlock):
        raise ValueError("Native codec needs typed DuoCodecBlock")
    RealizationConditionTicket(c.session_id, c.fence, c.block, c.tenant)
    if type(c.final) is not bool:
        raise ValueError("Invalid codec final flag")
    nv, na = 5, 29
    if (
        c.video.ndim != 4
        or tuple(c.video.shape[:2]) != (24, nv)
        or any(s < 2 or s % 2 for s in c.video.shape[2:])
        or tuple(c.audio.shape) != (2, 32, na)
    ):
        raise ValueError("Invalid Realization codec latent geometry")
    if any(not z.is_floating_point() or not torch.isfinite(z).all() for z in (c.video, c.audio)):
        raise ValueError("Nonfinite/nonfloating normalized codec latent")


def unpack_duo_latents(payload, *, height, width):
    """Inverse spatial/stereo packing for the released five-latent geometry."""
    frames, steps = 5, 29
    h, w = height // 16, width // 16
    video, audio = payload["video_latent"], payload["audio_latent"]
    if (
        height % 32
        or width % 32
        or video.shape != (1, frames * (h // 2) * (w // 2), 96)
        or audio.shape != (1, 2 * steps, 32)
    ):
        raise ValueError("Native Realization packed output geometry mismatch")
    v = video.reshape(frames, h // 2, w // 2, 24, 2, 2).permute(3, 0, 1, 4, 2, 5).reshape(24, frames, h, w)
    a = audio.reshape(2, steps, 32).permute(0, 2, 1)
    return v.contiguous(), a.contiguous()


@dataclass
class _CodecSession:
    fence: int
    tenant: str
    decoder: DuoExactVideoDecoder
    video_shape: torch.Size
    next_block: int = 0


class DuoCodecPipeline(nn.Module):
    _dit_modules = []
    _encoder_modules = []
    _vae_modules = ["video", "audio"]
    weights_sources = ()
    dummy_run_num_frames = 0  # startup has no session/reference; never fabricate one

    def __init__(self, od_config):
        super().__init__()
        pc = od_config.parallel_config
        if (
            od_config.dtype != torch.float32
            or od_config.step_execution
            or pc.tensor_parallel_size != 1
            or pc.sequence_parallel_size != 1
            or od_config.enable_cpu_offload
            or od_config.enable_layerwise_offload
            or od_config.quantization_config is not None
            or od_config.enable_sleep_mode
        ):
            raise ValueError("Duo Codec requires single-device request execution with resident FP32 weights")
        self.od_config = od_config
        self.options = od_config.model_config.get("duo_codec", {})
        self.max_sessions = self.options.get("max_sessions", 4)
        self.max_retired_sessions = self.options.get("max_retired_sessions", 4096)
        # The official lifecycle RPC retires an epoch on close or cancellation.
        device = torch.empty(0).device
        self.video = load_codec("video", od_config.model, trust_remote_code=od_config.trust_remote_code).to(device)
        cache_bf16_decoder_weights(self.video)
        self.audio = load_codec("audio", od_config.model, trust_remote_code=od_config.trust_remote_code).to(device)
        self.sessions = {}
        self.retired_fences = {}

    def load_weights(self, weights):
        if any(True for _ in weights):
            raise ValueError("Original codec weights were already strictly loaded")
        return {name for name, _ in self.named_parameters()}

    @property
    def device(self):
        return next(self.video.parameters()).device

    def close_session(self, session_id, fence):
        session = self.sessions.get(session_id)
        if session is not None:
            if session.fence != fence:
                raise ValueError("Stale codec fence")
            self.sessions.pop(session_id)
        # A reservation may be cancelled before the codec sees its first block.
        # Unknown closes allocate no codec fence state; scheduler owns tickets.
        if session is not None or session_id in self.retired_fences:
            self.retired_fences[session_id] = max(fence, self.retired_fences.get(session_id, -1))

    def _decode_block(self, block):
        validate_codec_block(block)
        session = self.sessions.get(block.session_id)
        if session is None:
            if block.block != 0 or block.fence <= self.retired_fences.get(block.session_id, -1):
                raise ValueError("Duo Codec requires a fresh block zero")
            if len(self.sessions) >= self.max_sessions:
                raise BufferError("Duo Codec session limit")
            if len(self.retired_fences) + len(self.sessions) >= self.max_retired_sessions:
                raise BufferError("Duo Codec fence registry full")
            session = _CodecSession(block.fence, block.tenant, DuoExactVideoDecoder(self.video), block.video.shape)
            self.sessions[block.session_id] = session
        if (session.fence, session.tenant, session.next_block) != (
            block.fence,
            block.tenant,
            block.block,
        ) or block.video.shape != session.video_shape:
            raise ValueError("Stale or noncontiguous Duo Codec block")
        try:
            with torch.inference_mode(), current_omni_platform.device(self.device):
                rgb = session.decoder.decode(block.video)
                z = block.audio.to(self.device).float() * self.audio.duo_latents_std[None, :, None]
                z = z + self.audio.duo_latents_mean[None, :, None]
                with torch.jit.optimized_execution(False):
                    wave = self.audio.decode(z).sample.squeeze(1).float()
                if wave.shape != (2, 23200) or not torch.isfinite(wave).all():
                    raise ValueError("Invalid Duo decoded audio")
            count = sample_boundary(block.block + 1) - sample_boundary(block.block)
            payload = encode_av_chunk(rgb, wave[:, :count].cpu(), block.block)
        except Exception:
            self.close_session(block.session_id, block.fence)
            raise

        session.next_block += 1
        if block.final:
            self.close_session(block.session_id, block.fence)
        return DiffusionOutput(
            custom_output={
                "payload": payload,
                "metadata": {"session_id": block.session_id, "fence": block.fence, "block": block.block},
            }
        )

    def forward(self, batch):
        return [self._decode_block(request.prepared_layout) for request in batch.requests]

    def close(self):
        self.sessions.clear()
        self.retired_fences.clear()


def get_duo_codec_pre_process_func(od_config):
    def preprocess(request):
        if request.prepared_layout is None:
            from .wire import codec_from_wire

            request.prepared_layout = codec_from_wire(request.prompt["additional_information"]["duo_codec"])
        c = request.prepared_layout
        validate_codec_block(c)
        request.batch_compatibility_key = ("duo_codec", tuple(c.video.shape), str(c.video.dtype))
        return request

    return preprocess
