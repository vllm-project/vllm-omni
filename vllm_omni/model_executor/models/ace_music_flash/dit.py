# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""High-performance ACE-Music-V1-Flash DiT runner for vLLM-Omni Stage 1.

Features:
  - Keeps prompt & lyrics encoders resident on GPU in BF16 (no slow 4-bit bnb or CPU parking)
  - LRU cache for encoded text conditions
  - Step-invariant hoisting + folded projections via :class:`FlowText2Music`
  - Optional ``torch.compile`` on ``FlowText2Music.forward_step``
  - Optional per-window latency instrumentation
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from safetensors import safe_open
from torch import Tensor, nn
from transformers import AutoTokenizer
from vllm.logger import init_logger

from .contract import Condition, format_condition
from .dit_model import FlowText2Music
from .dit_noise import seeded_noise
from .dit_sampling import flow_sample
from .dit_tower import AceQwen35Tower
from .timeline import WINDOW_FRAMES

logger = init_logger(__name__)


def format_dit_condition(condition: Condition | dict[str, Any]) -> tuple[str, str]:
    """Format caption + metadata and lyrics strings via shared :mod:`contract` helpers."""
    cond = condition if isinstance(condition, Condition) else Condition.from_dict(condition)
    return format_condition(cond)


class AceMusicFlashDiT(nn.Module):
    """Text condition encoders + lossless BF16 FlowText2Music 2B DiT."""

    def __init__(
        self,
        assets: Path,
        device: torch.device | str,
        *,
        use_compile: bool = True,
        use_cudagraph: bool = True,
    ) -> None:
        super().__init__()
        assets = Path(assets)
        self.device = torch.device(device)
        config = json.loads((assets / "config.json").read_text(encoding="utf-8"))
        if int(config["patch_size"]) != 1:
            raise ValueError("ACE-Music-V1-Flash requires a Patch1 DiT checkpoint")
        self.settings: dict[str, Any] = config["sampler"]
        self.tokenizer = AutoTokenizer.from_pretrained(assets / "tokenizer", local_files_only=True)
        self.text_cache: dict[str, OrderedDict[str, Tensor]] = {"prompt": OrderedDict(), "lyric": OrderedDict()}

        with safe_open(str(assets / "weights.safetensors"), framework="pt", device="cpu") as archive:
            tensors = {key: archive.get_tensor(key) for key in archive.keys()}

        def _load_tower(
            prefix: str,
            norm_key: str,
            spec: dict[str, Any],
            *,
            bidirectional: bool,
            fuse: bool = False,
        ) -> AceQwen35Tower:
            state = {
                key.removeprefix(prefix): tensors.pop(key).to(self.device)
                for key in tuple(tensors)
                if key.startswith(prefix)
            }
            return AceQwen35Tower(
                spec,
                state,
                tensors.pop(norm_key).to(self.device),
                self.device,
                bidirectional=bidirectional,
                fuse_projections=fuse,
            )

        self.prompt_embed = nn.Embedding.from_pretrained(tensors.pop("prompt_encoder.embed_tokens.weight")).to(
            self.device
        )
        self.lyric_embed = nn.Embedding.from_pretrained(tensors.pop("lyrics_encoder.embed_tokens.weight")).to(
            self.device
        )
        self.prompt_tower = _load_tower(
            "prompt_encoder.transformer.",
            "prompt_encoder.norm.weight",
            config["text_tower"],
            bidirectional=False,
        )
        self.lyric_tower = _load_tower(
            "lyrics_encoder.transformer.",
            "lyrics_encoder.norm.weight",
            config["text_tower"],
            bidirectional=False,
        )
        backbone = _load_tower(
            "model.transformer.",
            "model.final_norm.weight",
            config["tower"],
            bidirectional=True,
            fuse=True,
        )

        self.gdn_backend = backbone.gdn_backend
        self.conv_backend = backbone.conv_backend
        self.attention_backend = backbone.attention

        for key in ("prompt_null_emb", "lyrics_null_emb"):
            tensors.pop(key, None)
        self.register_buffer("silence", tensors.pop("silence_latents")[0].to(self.device), persistent=False)

        state = {key.removeprefix("model."): value for key, value in tensors.items()}
        with torch.device("meta"):
            model = FlowText2Music(config["tower"]["hidden_size"], config["text_tower"]["hidden_size"], state)
        model.load_state_dict(state, strict=True, assign=True)
        model.transformer = backbone
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.model.build_fused_projections()

        self.use_cudagraph = bool(use_cudagraph and self.device.type == "cuda")
        self._step_fn = (
            torch.compile(self.model.forward_step, dynamic=True)
            if (use_compile and self.device.type == "cuda")
            else self.model.forward_step
        )
        self._graph_cache: OrderedDict[tuple[int, int], dict[str, Any]] = OrderedDict()
        self._graph_pool = torch.cuda.graphs.graph_pool_handle() if self.use_cudagraph else None
        self._graph_warmed = False
        self._graph_cache_limit = 128

        logger.info(
            "ACE-Music-V1-Flash DiT loaded: device=%s gdn=%s conv=%s attn=%s compile=%s cudagraph=%s",
            self.device,
            self.gdn_backend,
            self.conv_backend,
            self.attention_backend,
            use_compile,
            self.use_cudagraph,
        )

    def _get_or_capture_graph(
        self,
        value: Tensor,
        t_tensor: Tensor,
        prefix_tokens: Tensor,
        static_audio_bias: Tensor,
        cos: Tensor,
        sin: Tensor,
        reverse: Tensor,
        audio_start: int,
    ) -> dict[str, Any] | None:
        key = (int(prefix_tokens.shape[1]), int(value.shape[0]))
        entry = self._graph_cache.get(key)
        if entry is not None:
            self._graph_cache.move_to_end(key)
            entry["prefix_tokens"].copy_(prefix_tokens)
            entry["static_audio_bias"].copy_(static_audio_bias)
            entry["cos"].copy_(cos)
            entry["sin"].copy_(sin)
            entry["reverse"].copy_(reverse)
            return entry

        try:
            static_val = value.clone()
            static_t = t_tensor.clone()
            static_prefix = prefix_tokens.clone()
            static_bias = static_audio_bias.clone()
            static_cos = cos.clone()
            static_sin = sin.clone()
            static_rev = reverse.clone()

            # Run side-stream warmup only on the first capture to populate cuBLAS/Triton
            # workspaces; subsequent unseen (prefix_len, audio_len) shapes capture directly
            # into the shared pool, saving ~60 ms per new window (e.g. Win0 TTFA & tails).
            if not self._graph_warmed:
                s = torch.cuda.Stream(device=self.device)
                s.wait_stream(torch.cuda.current_stream(device=self.device))
                with torch.cuda.stream(s):
                    for _ in range(2):
                        _ = self._step_fn(
                            static_val,
                            static_t,
                            static_prefix,
                            static_bias,
                            static_cos,
                            static_sin,
                            static_rev,
                        )
                torch.cuda.current_stream(device=self.device).wait_stream(s)
                self._graph_warmed = True

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._graph_pool):
                static_out = self._step_fn(
                    static_val,
                    static_t,
                    static_prefix,
                    static_bias,
                    static_cos,
                    static_sin,
                    static_rev,
                )

            entry = {
                "graph": graph,
                "value": static_val,
                "t": static_t,
                "prefix_tokens": static_prefix,
                "static_audio_bias": static_bias,
                "cos": static_cos,
                "sin": static_sin,
                "reverse": static_rev,
                "out": static_out,
            }
            self._graph_cache[key] = entry
            if len(self._graph_cache) > self._graph_cache_limit:
                self._graph_cache.popitem(last=False)
            return entry
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            # Degrade only this window to compiled eager; do NOT permanently disable
            # CUDA graphs for subsequent requests.
            logger.warning("ACE-Music-V1-Flash DiT CUDA Graph capture skipped for shape %s: %s", key, exc)
            return None

    @torch.inference_mode()
    def encode_conditions(self, condition: dict[str, Any]) -> tuple[Tensor, Tensor]:
        """Encode caption and lyrics with LRU caching."""
        prompt_text, lyric_text = format_dit_condition(condition)
        outputs: list[Tensor] = []
        specs = (
            ("prompt", prompt_text, 512, self.prompt_embed, self.prompt_tower),
            ("lyric", lyric_text, 2048, self.lyric_embed, self.lyric_tower),
        )
        for name, text, limit, embed, tower in specs:
            cache = self.text_cache[name]
            if text not in cache:
                ids = self.tokenizer(
                    text,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=limit,
                    return_tensors="pt",
                ).input_ids.to(embed.weight.device)
                tokens = embed(ids).to(self.device)
                encoded = tower(tokens, tower.positions(int(ids.shape[1]), tokens.dtype))
                cache[text] = encoded
                if len(cache) > 128:
                    cache.popitem(last=False)
            cache.move_to_end(text)
            outputs.append(cache[text])
        return outputs[0], outputs[1]

    @torch.inference_mode()
    def generate(
        self,
        music_tokens: Tensor | list[int],
        condition: dict[str, Any],
        reference: Tensor,
        *,
        seed: int | None = None,
        redo: int = 16,
        steps: int = 15,
        sampler: str = "ab3",
        full_context: bool = False,
        noise: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Denoise one streaming window or full song of music tokens into ``[frames, 128]`` latents."""
        started = perf_counter()
        device = self.device
        codes = torch.as_tensor(music_tokens, dtype=torch.long, device=device).reshape(-1)
        frames = int(codes.shape[0])
        reference = torch.as_tensor(reference, device=device, dtype=torch.float32)
        if reference.ndim != 2 or reference.shape[1] != 128 or not 0 <= redo <= len(reference) < frames:
            raise ValueError(f"Invalid reference {tuple(reference.shape)} or redo={redo} for frames={frames}")
        if not full_context and frames > WINDOW_FRAMES:
            raise ValueError(f"music-token window {frames} exceeds WINDOW_FRAMES={WINDOW_FRAMES}")

        prompt_h, lyric_h = self.encode_conditions(condition)

        padded = frames + (frames % 2 if full_context else 0)
        source = self.silence.repeat(math.ceil(padded / len(self.silence)), 1)[:padded]
        if padded > frames:
            codes = torch.cat((codes, codes[-1:].expand(padded - frames)))

        if noise is None:
            rows = frames if full_context else WINDOW_FRAMES
            if seed is None:
                noise = torch.randn((rows, 128), device=device, dtype=torch.float32)[:frames]
            else:
                noise = seeded_noise(rows, int(seed)).to(device)[:frames]
        else:
            noise = torch.as_tensor(noise, dtype=torch.float32, device=device)
            if not full_context and noise.shape == (WINDOW_FRAMES, 128):
                noise = noise[:frames]

        initial = torch.cat((noise, source[frames:])) if padded > frames else noise
        mask = torch.arange(padded, device=device) < frames
        chunk_mask = mask.long()
        locked = int(reference.shape[0]) - redo

        prepared = self.model.prepare_window(source, chunk_mask, codes, prompt_h, lyric_h)
        cos, sin = prepared.positions
        prefix_tokens = prepared.prefix_tokens
        static_audio_bias = prepared.static_audio_bias
        reverse = prepared.reverse
        audio_start = prepared.audio_start
        step_fn = self._step_fn
        has_pad = padded > frames
        graph_entry: dict[str, Any] | None = None
        if self.use_cudagraph:
            dummy_t = torch.ones((1,), device=device, dtype=torch.float32)
            graph_entry = self._get_or_capture_graph(
                initial, dummy_t, prefix_tokens, static_audio_bias, cos, sin, reverse, audio_start
            )

        def velocity(x0: Tensor, eps: Tensor, raw_t: float, t_tensor: Tensor) -> Tensor:
            state = (1.0 - raw_t) * x0 + raw_t * eps
            if locked:
                state = state.clone()
                state[:locked] = (1.0 - raw_t) * reference[:locked] + raw_t * noise[:locked]
            value = torch.where(mask[:, None], state, source) if has_pad else state
            if graph_entry is not None:
                graph_entry["value"].copy_(value)
                graph_entry["t"].copy_(t_tensor)
                graph_entry["graph"].replay()
                return graph_entry["out"].float()
            return step_fn(
                value,
                t_tensor,
                prefix_tokens,
                static_audio_bias,
                cos,
                sin,
                reverse,
            ).float()

        nfe = steps + int(sampler == "ab3")
        native_sampler = "euler" if sampler in ("euler16", "euler50") else sampler
        shift = float(self.settings["shift"])
        result = flow_sample(native_sampler, velocity, initial, nfe, shift)[:frames]
        if locked:
            result[:locked] = reference[:locked]
        if redo:
            blend = torch.linspace(0.0, 1.0, redo, device=device)[:, None]
            result[locked : len(reference)] = torch.lerp(reference[locked:], result[locked : len(reference)], blend)

        elapsed_ms = (perf_counter() - started) * 1000.0
        return result, {
            "frames": frames,
            "steps": steps,
            "nfe": nfe,
            "sampler": sampler,
            "elapsed_ms": elapsed_ms,
        }


__all__ = ["AceMusicFlashDiT", "format_dit_condition"]
