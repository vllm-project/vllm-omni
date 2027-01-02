# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
# Conditioning and temporal decode arithmetic adapted from SolarWM, Copyright 2026 SolarWM Contributors (Apache-2.0).

from __future__ import annotations

import contextlib
import itertools
from contextlib import AbstractContextManager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.packed_tokens import minimax_h3_patchify_video_latent
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from diffusers import AutoencoderKLMiniMaxH3

    from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE


class SparkARVideoVAE(nn.Module):
    def __init__(self, model: AutoencoderKLMiniMaxH3) -> None:
        super().__init__()
        self.model = model
        self.config_dict = dict(model.config)

    @property
    def device(self) -> torch.device:
        override = getattr(self, "_device_override", None)
        return override if override is not None else next(self.model.parameters()).device

    def _model_dtype(self) -> torch.dtype:
        first = next(self.model.parameters(), None)
        return first.dtype if first is not None else torch.float32

    def _encoder_dtype(self) -> torch.dtype:
        encoder = getattr(self.model, "encoder", None)
        first = next(encoder.parameters(), None) if encoder is not None else None
        return first.dtype if first is not None else self._model_dtype()

    def _decode_tiling_context(self, _latent: torch.Tensor) -> AbstractContextManager:
        amp_dtype = torch.bfloat16 if self._model_dtype() == torch.bfloat16 else torch.float16
        return torch.autocast(self.device.type, dtype=amp_dtype, enabled=self.device.type == "cuda")

    def _denormalize_latent(self, latent: torch.Tensor) -> torch.Tensor:
        shape = (1, int(self.config_dict["latent_channels"]), 1, 1, 1)
        mean = torch.tensor(self.config_dict["latents_mean"], device=latent.device, dtype=torch.float32).view(shape)
        std = torch.tensor(self.config_dict["latents_std"], device=latent.device, dtype=torch.float32).view(shape)
        denorm = latent.float() * std + mean
        if self.device.type != "cuda":
            return denorm.to(self._model_dtype())
        return denorm

    @staticmethod
    def _normalize_decoded_frames(decoded: torch.Tensor) -> torch.Tensor:
        if decoded.ndim != 5 or decoded.shape[1] != 3:
            raise ValueError("SparkStreamer H3 VAE expects decoded [B,3,T,H,W] pixels")
        shape = (1, 3, 1, 1, 1)
        mean = decoded.new_tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(shape)
        std = decoded.new_tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(shape)
        return (decoded.float() * std + mean).clamp(0, 1)

    @torch.inference_mode()
    def encode_image(self, image: Image.Image, *, height: int, width: int) -> torch.Tensor:
        if not isinstance(image, Image.Image):
            raise TypeError("SparkStreamer H3 anchor must be a PIL image")
        if image.size != (width, height):
            raise ValueError("SparkStreamer H3 anchor must already match the requested output size")
        pixels = torch.from_numpy(np.asarray(image.convert("RGB")).copy()).permute(2, 0, 1)
        pixels = pixels.to(device=self.device, dtype=torch.float32).view(1, 3, 1, height, width)
        mean = pixels.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
        std = pixels.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
        normalized = ((pixels.div(255.0) - mean) / std).to(dtype=self._encoder_dtype())
        posterior = self.model.encode(normalized, return_dict=False)[0]
        latent = posterior.sample(generator=torch.Generator().manual_seed(42))
        latent = latent.to(torch.float16).float().cpu()
        channels = int(self.config_dict["latent_channels"])
        latent_mean = torch.tensor(self.config_dict["latents_mean"], device="cpu", dtype=torch.float32).view(
            1, channels, 1, 1, 1
        )
        latent_std = torch.tensor(self.config_dict["latents_std"], device="cpu", dtype=torch.float32).view(
            1, channels, 1, 1, 1
        )
        latent = ((latent - latent_mean) / latent_std).to(torch.bfloat16)
        if latent.shape[2] != 1 or latent.shape[-2] % 2 or latent.shape[-1] % 2:
            raise ValueError("SparkStreamer H3 anchor VAE returned incompatible latent geometry")
        return minimax_h3_patchify_video_latent(latent, patch_size=(1, 2, 2))

    @torch.inference_mode()
    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        with self._decode_tiling_context(latent):
            decoded = self.model.decode(self._denormalize_latent(latent), return_dict=False)[0]
        return self._normalize_decoded_frames(decoded)


class _Tile(nn.Module):
    def __init__(self, post_quant_conv: nn.Module, decoder: nn.Module) -> None:
        super().__init__()
        self.pqc = post_quant_conv
        self.dec = decoder

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(self.pqc(z))


def narrow_vae_weights(model) -> tuple[int, int]:
    before = after = 0
    for module in [*model.decoder.modules(), model.post_quant_conv]:
        if not isinstance(module, (nn.Linear, nn.Conv3d)):
            continue
        for tensor in (module.weight, module.bias):
            if tensor is None or tensor.dtype == torch.float16:
                continue
            before += tensor.numel() * tensor.element_size()
            narrowed = tensor.data.to(torch.float16)
            tensor.data = narrowed
            after += narrowed.numel() * narrowed.element_size()
    return before, after


def _null_context():
    return contextlib.nullcontext()


def install(decoder, copies: int = 4) -> GraphTiles | None:
    model = decoder.vae.model
    if decoder.device.type != "cuda" or not callable(getattr(model, "_split_tiles", None)):
        return None
    if getattr(model, "_sparkar_tile_parallel", None) is not None:
        return None
    if getattr(decoder, "_sparkar_graph_tiles", None) is not None:
        return decoder._sparkar_graph_tiles
    narrow_vae_weights(model)
    tiles = GraphTiles(model, decoder.device, copies)
    decoder._native_decode = tiles.decode_clip
    decoder._sparkar_graph_tiles = tiles
    return tiles


def capture_with_resident_blocks(decoder, latent_height: int, latent_width: int, *, copies: int = 4):
    del latent_height, latent_width
    model = decoder.vae.model
    hooks = getattr(getattr(model, "decoder", None), "_sparkar_layerwise_hooks", None)
    if hooks:
        return None
    return install(decoder, copies=copies)


def _normalize_device(device: torch.device) -> torch.device:
    if device.type == current_omni_platform.device_type and device.index is None:
        return torch.device(device.type, current_omni_platform.current_device())
    return device


def replica_devices(
    media: torch.device, world: int, peak_growth: int, replica_bytes: int, margin: int = 2 << 30
) -> list[torch.device]:
    media = _normalize_device(media)
    chosen = []
    for index in range(min(world, current_omni_platform.get_device_count())):
        device = torch.device(current_omni_platform.device_type, index)
        if device == media:
            continue
        free, _ = current_omni_platform.get_device_memory(device)
        if free - peak_growth - replica_bytes > margin:
            chosen.append(device)
    return chosen


class GraphTiles:
    def __init__(self, model, device: torch.device, copies: int) -> None:
        self.model, self.device, self.copies = model, _normalize_device(device), copies
        self.tile = _Tile(model.post_quant_conv, model.decoder)
        self.graphs: dict[tuple[int, ...], list[SimpleNamespace]] = {}
        self.replicas: list[SimpleNamespace] = []
        self.spread = False

    def weight_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in itertools.chain(self.tile.parameters(), self.tile.buffers()))

    def _capture(self, shape: tuple[int, ...], device: torch.device, tensors=None) -> SimpleNamespace:
        def run(x):
            return self.tile(x) if tensors is None else torch.func.functional_call(self.tile, tensors, (x,))

        with torch.accelerator.device_index(device.index):
            inp = torch.zeros(shape, device=device, dtype=torch.float32)
            stream = torch.cuda.Stream(device)
            graph = torch.cuda.CUDAGraph()
            main = torch.cuda.current_stream(device)
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                run(inp)
                stream.synchronize()
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    out = run(inp)
                finally:
                    graph.capture_end()
            main.wait_stream(stream)
        return SimpleNamespace(graph=graph, inp=inp, out=out, stream=stream)

    def tile_shape(self, decoder, latent_height: int, latent_width: int, frames: int = 7) -> tuple[int, ...]:
        model = self.model
        ratio = model.spatial_compression_ratio
        _, yl, _ = model._split_tiles(
            latent_height * ratio, model.tile_sample_min_height, model.tile_sample_min_overlap_height
        )
        _, xl, _ = model._split_tiles(
            latent_width * ratio, model.tile_sample_min_width, model.tile_sample_min_overlap_width
        )
        return 1, int(decoder.vae.config_dict["latent_channels"]), frames, yl[0] // ratio, xl[0] // ratio

    def prewarm(
        self, decoder, latent_height: int, latent_width: int, replicas=(), replica_copies: int = 4, always=()
    ) -> None:
        model = decoder.vae.model
        layerwise = bool(getattr(getattr(model, "decoder", None), "_sparkar_layerwise_hooks", None))
        shape = self.tile_shape(decoder, latent_height, latent_width)
        probe = torch.zeros(shape, device=self.device)
        resident = resident_for_capture(model, self.device) if layerwise else _null_context()
        with resident:
            with torch.inference_mode(), decoder.vae._decode_tiling_context(probe):
                if shape not in self.graphs:
                    self.graphs[shape] = [self._capture(shape, self.device) for _ in range(self.copies)]
                for device, every in [*((d, False) for d in replicas), *((d, True) for d in always)]:
                    tensors = {
                        name: t.detach().to(device)
                        for name, t in itertools.chain(self.tile.named_parameters(), self.tile.named_buffers())
                    }
                    caps = [self._capture(shape, device, tensors) for _ in range(replica_copies)]
                    self.replicas.append(
                        SimpleNamespace(device=device, tensors=tensors, graphs={shape: caps}, always=every)
                    )
        for device in [self.device, *replicas, *always]:
            torch.accelerator.synchronize(device)

    def _replay(self, copies, device, tiles) -> list[torch.Tensor]:
        main = self._begin(copies, device)
        outs = [self._step(copies, main, index, tile) for index, tile in enumerate(tiles)]
        self._end(copies, main)
        return outs

    @staticmethod
    def _begin(copies, device):
        main = torch.cuda.current_stream(device)
        for copy in copies:
            copy.stream.wait_stream(main)
        return main

    @staticmethod
    def _step(copies, main, index: int, tile: torch.Tensor) -> torch.Tensor:
        copy = copies[index % len(copies)]
        with torch.cuda.stream(copy.stream):
            copy.inp.copy_(tile)
            copy.graph.replay()
            out = copy.out.clone()
        out.record_stream(main)
        return out

    @staticmethod
    def _end(copies, main) -> None:
        for copy in copies:
            main.wait_stream(copy.stream)

    def _run(self, tiles: list[torch.Tensor]) -> list[torch.Tensor]:
        shape = tuple(tiles[0].shape)
        if any(tuple(tile.shape) != shape for tile in tiles):
            return [self.tile(tile) for tile in tiles]
        copies = self.graphs.get(shape)
        if copies is None:
            copies = self.graphs[shape] = [self._capture(shape, self.device) for _ in range(self.copies)]
        workers = [rep for rep in self.replicas if shape in rep.graphs and (self.spread or rep.always)]
        if not workers:
            return self._replay(copies, self.device, tiles)
        lanes = [SimpleNamespace(device=self.device, copies=copies, idx=list(range(0, len(tiles), len(workers) + 1)))]
        for n, rep in enumerate(workers, 1):
            idx = list(range(n, len(tiles), len(workers) + 1))
            if idx:
                lanes.append(
                    SimpleNamespace(
                        device=rep.device,
                        copies=rep.graphs[shape],
                        idx=idx,
                        batch=torch.cat([tiles[i] for i in idx]).to(rep.device),
                    )
                )
        for lane in lanes:
            with torch.accelerator.device_index(lane.device.index):
                lane.main = self._begin(lane.copies, lane.device)
            lane.outs = []
        for step in range(max(len(lane.idx) for lane in lanes)):
            for lane in lanes:
                if step < len(lane.idx):
                    tile = tiles[lane.idx[step]] if lane.device == self.device else lane.batch[step : step + 1]
                    lane.outs.append(self._step(lane.copies, lane.main, step, tile))
        outs: list[torch.Tensor | None] = [None] * len(tiles)
        for lane in lanes:
            with torch.accelerator.device_index(lane.device.index):
                self._end(lane.copies, lane.main)
            if lane.device == self.device:
                for i, out in zip(lane.idx, lane.outs):
                    outs[i] = out
            else:
                with torch.accelerator.device_index(lane.device.index):
                    result = torch.cat(lane.outs)
                back = result.to(self.device)
                for j, i in enumerate(lane.idx):
                    outs[i] = back[j : j + 1]
        return outs

    def decode_clip(self, z: torch.Tensor) -> torch.Tensor:
        model = self.model
        if not model.use_tiling:
            return self.tile(z)
        ratio = model.spatial_compression_ratio
        ys, yl, yo = model._split_tiles(
            z.shape[-2] * ratio, model.tile_sample_min_height, model.tile_sample_min_overlap_height
        )
        xs, xl, xo = model._split_tiles(
            z.shape[-1] * ratio, model.tile_sample_min_width, model.tile_sample_min_overlap_width
        )
        with torch.accelerator.device_index(self.device.index):
            outs = self._run(
                [
                    z[..., i // ratio : i // ratio + h // ratio, j // ratio : j // ratio + w // ratio]
                    for i, h in zip(ys, yl)
                    for j, w in zip(xs, xl)
                ]
            )
        cols = len(xs)
        return model._stitch_tiles([outs[r * cols : (r + 1) * cols] for r in range(len(ys))], yo, xo)


_LAYERWISE_STATE = "_sparkar_layerwise_hooks"

_BLOCKS_RESIDENT_PER_CAPTURE = 4


def install_vae_layerwise(model: nn.Module, device: torch.device, *, pin_memory: bool = True) -> dict[str, Any]:
    decoder = getattr(model, "decoder", None)
    blocks = list(getattr(decoder, "transformer_blocks", []) or [])
    if len(blocks) < 2:
        raise ValueError("VAE layerwise streaming requires a multi-block decoder")
    if any(p.device.type != "cpu" for p in blocks[0].parameters()):
        raise ValueError("VAE decoder blocks must start on the host before streaming is installed")

    from vllm_omni.diffusion.offloader.component_utils import move_non_block_state_to_device
    from vllm_omni.diffusion.offloader.layerwise_backend import _install_layerwise_hook_group

    streamed = sum(p.numel() * p.element_size() for block in blocks for p in block.parameters())
    stream = torch.cuda.Stream(device=device)
    hooks = _install_layerwise_hook_group(blocks, device, stream, pin_memory)
    move_non_block_state_to_device(model, [blocks], device)
    decoder._sparkar_layerwise_hooks = hooks
    decoder._sparkar_layerwise_groups = [blocks]

    resident = sum(p.numel() * p.element_size() for p in model.parameters() if p.device.type == "cuda")
    return {
        "blocks": len(blocks),
        "resident_gib": resident / 2**30,
        "streamed_gib": streamed / 2**30,
        "pin_memory": pin_memory,
    }


def report_vae_layerwise(model: nn.Module) -> str:
    decoder = getattr(model, "decoder", None)
    hooks = getattr(decoder, "_sparkar_layerwise_hooks", None) or []
    return f"vae-layerwise blocks={len(hooks)}"


class resident_for_capture:
    def __init__(self, model: nn.Module, device: torch.device) -> None:
        self.model = model
        self.device = device
        self._blocks: list[nn.Module] = []
        self._active = False

    def __enter__(self) -> resident_for_capture:
        from vllm_omni.diffusion.offloader.layerwise_backend import remove_block_hook

        decoder = getattr(self.model, "decoder", None)
        groups = getattr(decoder, "_sparkar_layerwise_groups", None) or []
        self._blocks = list(groups[0]) if groups else []
        self._hooks = list(getattr(decoder, _LAYERWISE_STATE, None) or [])
        if not self._blocks or not self._hooks:
            return self
        self._active = True
        for hook in self._hooks:
            hook.restore_next_block()
        for block in self._blocks:
            remove_block_hook(block)
            block.to(self.device)
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if not self._active:
            return
        from vllm_omni.diffusion.offloader.layerwise_backend import _install_layerwise_hook_group

        for block in self._blocks:
            block.to("cpu")
        stream = torch.cuda.Stream(device=self.device)
        hooks = _install_layerwise_hook_group(self._blocks, self.device, stream, True)
        decoder = getattr(self.model, "decoder", None)
        decoder._sparkar_layerwise_hooks = hooks
        decoder._sparkar_layerwise_groups = [self._blocks]
        self._active = False


def decode_group(ranks: list[int]) -> dist.ProcessGroup | None:
    if not dist.is_initialized():
        return None
    try:
        return dist.new_group(ranks=ranks, backend="nccl", use_local_synchronization=True)
    except Exception:
        return None


def install_tile_parallel(
    model: Any,
    *,
    group: dist.ProcessGroup,
    rank: int,
    world: int,
    fanin_group: dist.ProcessGroup | None = None,
) -> dict[str, Any] | None:
    if world <= 1 or not getattr(model, "use_tiling", False):
        return None
    if getattr(model, "_sparkar_tile_parallel", None) is not None:
        return None
    ratio = int(model.spatial_compression_ratio)
    counters = {"calls": 0, "tiles": 0}
    comm = fanin_group or group

    def _decode_clip(z: torch.Tensor) -> torch.Tensor:
        height = z.shape[-2] * ratio
        width = z.shape[-1] * ratio
        y_indices, y_lengths, y_overlaps = model._split_tiles(
            height, model.tile_sample_min_height, model.tile_sample_min_overlap_height
        )
        x_indices, x_lengths, x_overlaps = model._split_tiles(
            width, model.tile_sample_min_width, model.tile_sample_min_overlap_width
        )
        entries = [(i, j) for i in range(len(y_indices)) for j in range(len(x_indices))]
        if len(entries) < world:
            if rank != 0:
                return None
            rows = [
                [
                    model.decoder(
                        model.post_quant_conv(
                            z[
                                ...,
                                y_indices[i] // ratio : y_indices[i] // ratio + y_lengths[i] // ratio,
                                x_indices[j] // ratio : x_indices[j] // ratio + x_lengths[j] // ratio,
                            ]
                        )
                    )
                    for j in range(len(x_indices))
                ]
                for i in range(len(y_indices))
            ]
            counters["calls"] += 1
            counters["tiles"] += len(entries)
            return model._stitch_tiles(rows, y_overlaps, x_overlaps)
        mine = entries[rank::world]

        decoded_local = []
        for i, j in mine:
            tile = z[
                ...,
                y_indices[i] // ratio : y_indices[i] // ratio + y_lengths[i] // ratio,
                x_indices[j] // ratio : x_indices[j] // ratio + x_lengths[j] // ratio,
            ]
            decoded_local.append(model.decoder(model.post_quant_conv(tile)))

        max_tasks = -(-len(entries) // world)
        max_height, max_width = max(y_lengths), max(x_lengths)
        sample = decoded_local[0]
        stacked = sample.new_zeros((max_tasks, *sample.shape[:-2], max_height, max_width))
        for index, tile in enumerate(decoded_local):
            stacked[index, ..., : tile.shape[-2], : tile.shape[-1]] = tile
        packed = stacked.contiguous()
        if rank == 0:
            gathered = packed.new_empty((world, *packed.shape))
            gathered[0] = packed
            pending = []
            for source in range(1, world):
                global_src = dist.get_global_rank(comm, source) if comm is not None else source
                work = dist.irecv(gathered[source], src=global_src, group=comm)
                if work is not None:
                    pending.append(work)
            for work in pending:
                work.wait()
            counters["calls"] += 1
            counters["tiles"] += len(entries)
            decoded: dict[tuple[int, int], torch.Tensor] = {}
            for source in range(world):
                for slot in range(max_tasks):
                    index = slot * world + source
                    if index >= len(entries):
                        continue
                    i, j = entries[index]
                    decoded[(i, j)] = gathered[source][slot][..., : y_lengths[i], : x_lengths[j]]
            rows = [[decoded[(i, j)] for j in range(len(x_indices))] for i in range(len(y_indices))]
            return model._stitch_tiles(rows, y_overlaps, x_overlaps)
        global_dst = dist.get_global_rank(comm, 0) if comm is not None else 0
        work = dist.isend(packed, dst=global_dst, group=comm)
        if work is not None:
            work.wait()
        return None

    model._decode_clip = _decode_clip
    model._sparkar_tile_parallel = counters
    return {"world": world, "rank": rank, "counters": counters}


@dataclass
class SparkARDecodeState:
    session_id: str
    max_frames: int | None = None
    pending: torch.Tensor | None = None
    overlap: torch.Tensor | None = None
    latent_frames: int = 0
    decoded_clips: int = 0
    emitted_frames: int = 0
    closed: bool = False
    failed: bool = False

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError("SparkStreamer H3 decoder requires a nonempty session_id")
        if self.max_frames is not None and (
            isinstance(self.max_frames, bool) or not isinstance(self.max_frames, int) or self.max_frames < 1
        ):
            raise ValueError("SparkStreamer H3 decoder max_frames must be a positive integer")

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.pending, self.overlap) if t is not None)

    def close(self) -> None:
        self.pending = None
        self.overlap = None
        self.closed = True

    def reset(self) -> None:
        self.close()
        self.latent_frames = self.decoded_clips = self.emitted_frames = 0
        self.closed = self.failed = False


class SparkARStreamingDecoder:
    def __init__(self, vae: MiniMaxH3VideoVAE | SparkARVideoVAE, *, device: torch.device | str) -> None:
        self.vae = vae
        self.device = torch.device(device)
        model = vae.model
        expected = {
            "tokens_chunk_size": 5,
            "token_drop": 3,
            "token_overlap": 2,
            "vae_ratio_t": 4,
            "frame_pre_padding": 3,
            "frame_overlap": 5,
            "clip_length": 17,
        }
        self._diffusers = callable(getattr(model, "_decode_clip", None))
        for name, value in expected.items():
            if self._diffusers and name == "vae_ratio_t":
                actual = model.temporal_compression_ratio
            elif self._diffusers and name in {"token_drop", "clip_length"}:
                actual = getattr(model.config, name)
            else:
                actual = getattr(model, name, None)
            if actual != value:
                raise ValueError(f"SparkStreamer H3 decoder requires {name}={value}")
        if bool(getattr(model, "isolated_last_frame", False)):
            raise ValueError("SparkStreamer H3 decoder does not support an isolated final frame")
        decode_name, blend_name = ("_decode_clip", "_blend") if self._diffusers else ("_adaptive_decode", "blend")
        self._native_decode = getattr(model, decode_name, None)
        self._blend = getattr(model, blend_name, None)
        if not callable(self._native_decode) or not callable(self._blend):
            raise ValueError("SparkStreamer H3 decoder requires native temporal clip primitives")
        if bool(getattr(vae, "encode_only", False)):
            raise ValueError("SparkStreamer H3 decoder requires a decode-capable video VAE")

    def state_bytes(self, height: int, width: int, *, batch_size: int = 1) -> int:
        if min(height, width, batch_size) < 1:
            raise ValueError("SparkStreamer H3 decoder dimensions must be positive")
        ratio = int(self.vae.model.spatial_compression_ratio if self._diffusers else self.vae.model.vae_ratio)
        if height % ratio or width % ratio:
            raise ValueError(f"SparkStreamer H3 decoder dimensions must be divisible by {ratio}")
        channels = int(self.vae.config_dict["latent_channels"])
        return batch_size * 4 * (6 * channels * (height // ratio) * (width // ratio) + 5 * 3 * height * width)

    @staticmethod
    def _check_active(state: SparkARDecodeState) -> None:
        if state.closed or state.failed:
            raise RuntimeError("SparkStreamer H3 decoder state is closed or failed; reset it before reuse")

    def _decode_clip(self, state: SparkARDecodeState, clip: torch.Tensor) -> torch.Tensor | None:
        clip = clip.to(device=self.device, dtype=torch.float32)
        with self.vae._decode_tiling_context(clip):
            decoded = self._native_decode(self.vae._denormalize_latent(clip))
        if decoded is None:
            state.decoded_clips += 1
            return None
        if decoded.ndim != 5 or decoded.shape[2] != clip.shape[2] * 4:
            raise RuntimeError("SparkStreamer H3 native VAE returned an incompatible temporal clip")
        part = decoded[:, :, 3:20]
        if state.overlap is not None:
            part = self._blend(state.overlap, part, 5, dim=-3)
        state.overlap = decoded[:, :, 23:40].clone()
        state.decoded_clips += 1
        return part

    def _publish(self, state: SparkARDecodeState, parts: list[torch.Tensor]) -> torch.Tensor | None:
        parts = [part for part in parts if part is not None]
        if not parts:
            return None
        raw = torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]
        count = int(raw.shape[2])
        if state.max_frames is not None:
            count = min(count, max(0, state.max_frames - state.emitted_frames))
        if count == 0:
            return None
        raw = raw[:, :, :count]
        if self._diffusers:
            frames = self.vae._normalize_decoded_frames(raw).contiguous()
        else:
            processor = getattr(self.vae.model, "processor", None)
            decoded = processor.revert_tensor(raw) if processor is not None else raw
            frames = self.vae._normalize_decoded_frames(decoded).contiguous()
        state.emitted_frames += count
        return frames

    @torch.inference_mode()
    def push(self, state: SparkARDecodeState, normalized_latents: torch.Tensor) -> torch.Tensor | None:
        self._check_active(state)
        try:
            channels = int(self.vae.config_dict["latent_channels"])
            if normalized_latents.ndim != 5 or normalized_latents.shape[1] != channels:
                raise ValueError(f"SparkStreamer H3 decoder expects [B,{channels},T,H,W] latents")
            if min(normalized_latents.shape) < 1:
                raise ValueError("SparkStreamer H3 decoder cannot append an empty latent tensor")
            latents = normalized_latents.to(device=self.device, dtype=torch.float32)
            if state.pending is not None:
                if state.pending.shape[:2] + state.pending.shape[3:] != latents.shape[:2] + latents.shape[3:]:
                    raise ValueError("SparkStreamer H3 decoder latent geometry changed within a session")
                latents = torch.cat((state.pending, latents), dim=2)
            state.latent_frames += int(normalized_latents.shape[2])
            parts = []
            while latents.shape[2] >= 7:
                parts.append(self._decode_clip(state, latents[:, :, :7]))
                latents = latents[:, :, 5:]
            state.pending = latents.clone()
            return self._publish(state, parts)
        except Exception:
            state.failed = True
            state.close()
            raise

    @torch.inference_mode()
    def flush(self, state: SparkARDecodeState) -> torch.Tensor | None:
        self._check_active(state)
        try:
            if state.pending is None:
                raise ValueError("SparkStreamer H3 decoder cannot flush an empty session")
            padding = (-(state.latent_frames + 3)) % 5
            count = (state.latent_frames + 3 + padding) // 5 - 1
            if count < 1:
                raise ValueError("SparkStreamer H3 decoder needs at least one complete temporal clip")
            latents = state.pending
            if padding:
                latents = torch.cat((latents, latents[:, :, -1:].repeat(1, 1, padding, 1, 1)), dim=2)
            parts = []
            while state.decoded_clips < count:
                parts.append(self._decode_clip(state, latents[:, :, :7]))
                latents = latents[:, :, 5:]
            if state.overlap is not None:
                parts.append(state.overlap)
            raw = torch.cat([p for p in parts if p is not None], dim=2) if any(p is not None for p in parts) else None
            trim = sum(1 if (state.latent_frames + index) % 5 == 0 else 4 for index in range(padding))
            if raw is not None and trim:
                raw = raw[:, :, :-trim]
            result = self._publish(state, [raw] if raw is not None else [])
            state.close()
            return result
        except Exception:
            state.failed = True
            state.close()
            raise
