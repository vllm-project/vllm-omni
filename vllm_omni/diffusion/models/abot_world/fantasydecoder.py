"""Request-local streaming state for the Iris FantasyDecoder."""

from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

from vllm_omni.experimental.ar_diffusion.streaming_decode import StreamingDecodeState


@dataclass
class _FantasyState(StreamingDecodeState):
    resolution: tuple[int, int] | None = None


class FantasyStreamingDecoder(nn.Module):
    def __init__(self, checkpoint_path: str, dtype: torch.dtype) -> None:
        super().__init__()
        try:
            from abot_world.iris.fantasydecoder import FantasyDecoder
            from abot_world.iris.fantasydecoder.model import LayerCache
        except ModuleNotFoundError as exc:
            raise ImportError("Install the ABot-World Iris source as described in the ABot-World recipe.") from exc

        source = FantasyDecoder(checkpoint_path)
        self.decoder = source.decoder.to(dtype=dtype)
        self.group_size = source.latent_chunk_size
        self.causal = source.latent_chunk_causal
        self._layer_cache = LayerCache
        cfg = self.decoder.config
        if (cfg.temporal_factor, cfg.spatial_factor, cfg.out_channels) != (4, 16, 3):
            raise ValueError("Expected a Wan2.2 FantasyDecoder with 4x temporal and 16x spatial RGB output.")
        self.config = SimpleNamespace(z_dim=48, scale_factor_temporal=4, scale_factor_spatial=16)

    @property
    def dtype(self) -> torch.dtype:
        return next(self.decoder.parameters()).dtype

    def persistent_state_bytes(self, height: int, width: int, dtype: torch.dtype) -> int:
        cfg = self.decoder.config
        per_token = 2 * cfg.num_kv_heads * cfg.head_dim * dtype.itemsize + 4 * torch.int64.itemsize
        layers = cfg.depth + cfg.temporal_factor * cfg.refinement_depth
        return height * width * cfg.window_frames * layers * per_token

    def new_decode_state(self, session_id: str) -> _FantasyState:
        return _FantasyState(session_id=session_id, feat_map=[])

    def declared_state_bytes(self, *, height: int, width: int, dtype: torch.dtype) -> int:
        return self.persistent_state_bytes(height // 16, width // 16, dtype)

    def release(self, state: StreamingDecodeState) -> None:
        state.release()

    @torch.inference_mode()
    def decode_chunk(self, latents: torch.Tensor, state: _FantasyState) -> torch.Tensor:
        if latents.ndim != 5 or latents.shape[:2] != (1, 48) or not latents.shape[2]:
            raise ValueError("FantasyDecoder requires nonempty normalized [1,48,T,H,W] latents.")
        cache = self.decoder.empty_state()
        if state.started:
            if state.resolution != latents.shape[-2:]:
                raise ValueError("FantasyDecoder stream resolution changed.")
            layers = [self._layer_cache(*state.feat_map[idx : idx + 4]) for idx in range(0, len(state.feat_map), 4)]
            cache.backbone = layers[: self.decoder.config.depth]
            cache.refinement = layers[self.decoder.config.depth :]
            cache.latent_frames_seen = state.frames_decoded
        outputs = []
        context = (
            torch.autocast("cuda", dtype=self.dtype)
            if latents.device.type == "cuda" and self.dtype in (torch.float16, torch.bfloat16)
            else nullcontext()
        )
        with context:
            for group in latents.to(dtype=self.dtype).split(self.group_size, dim=2):
                pixels, cache = self.decoder.stream_chunk(group, cache, causal_within_chunk=self.causal)
                outputs.append(pixels)
        frames = torch.cat(outputs, dim=1).float().clamp_(-1, 1).transpose(1, 2)
        state.feat_map = [
            tensor.clone(memory_format=torch.contiguous_format) if tensor is not None else None
            for layer in (*cache.backbone, *cache.refinement)
            for tensor in (layer.key, layer.value, layer.positions, layer.groups)
        ]
        state.resolution = (latents.shape[-2], latents.shape[-1])
        state.frames_decoded = cache.latent_frames_seen
        state.chunks_decoded += 1
        return frames
