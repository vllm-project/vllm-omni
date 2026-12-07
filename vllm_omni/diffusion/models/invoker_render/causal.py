# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch

from vllm_omni.diffusion.distributed.comm import all_to_all_5D
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
from vllm_omni.diffusion.models.minimax_h3.packed_sequence import _axis_from_sqrt_area, _video_t_grid, _video_t_span
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import (
    minimax_h3_patchify_video_latent,
    minimax_h3_unpatchify_video_tokens,
)
from vllm_omni.diffusion.models.taomate_h3.attention import (
    _STREAM_CONTEXT,
    StreamContext,
    StreamMode,
    TaoMateH3StreamingAttention,
    stream_context,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import ARDiffusionSegmentedKVState, SegmentHandle

from .schedule import DEFAULT_RECENT_LATENTS, Window, WindowPlanner


@dataclass
class _CausalContext(StreamContext):
    read_history: bool = True
    proxy_tokens: int = 0


class InvokerRenderAttention(TaoMateH3StreamingAttention):
    def can_stage_kv_only(self) -> bool:
        context = _STREAM_CONTEXT.get()
        return (
            isinstance(context, _CausalContext)
            and context.mode is StreamMode.CLEAN_COMMIT
            and context.proxy_tokens == 0
            and context.media_span is not None
            and self.layer_name is not None
            and self.layer_index is not None
            and self.vdn is None
            and self.to_gate_compress is None
        )

    @torch.compiler.disable
    def stage_kv_only(self, x: torch.Tensor, *, rope_table: torch.Tensor | None) -> None:
        context = _STREAM_CONTEXT.get()
        if not isinstance(context, _CausalContext) or context.media_span is None or self.layer_index is None:
            raise RuntimeError("Invalid Invoker-Render KV staging context")
        if rope_table is None:
            raise ValueError("Invoker-Render streaming attention requires the phase RoPE table")
        _, k, v, _, _ = self._project_qkv(x, rope_table)
        if self.ulysses_world_size > 1:
            stacked = all_to_all_5D(
                torch.stack((k, v), dim=1).unsqueeze(0),
                scatter_idx=3,
                gather_idx=1,
                group=self.ulysses_group,
            )
            k, v = stacked[0].unbind(1)
        if k.shape[0] != context.seq_len:
            raise RuntimeError("Invalid Invoker-Render packed attention context")
        _, used = context.media_span
        context.cache.assemble(self.layer_index, k[used:used], v[used:used], k[:used], v[:used])
        context.cache.stage(self.layer_index)

    @torch.compiler.disable
    def _streaming_attention(self, q, k, v, context: _CausalContext):
        if q.shape[0] != context.seq_len or context.media_span is None or self.layer_index is None:
            raise RuntimeError("Invalid Invoker-Render packed attention context")
        _, used = context.media_span
        proxy_tokens = context.proxy_tokens
        staged_tokens = proxy_tokens or used
        keys, values = context.cache.assemble(
            self.layer_index, k[staged_tokens:used], v[staged_tokens:used], k[:staged_tokens], v[:staged_tokens]
        )
        if not context.read_history:
            keys, values = keys[-used:], values[-used:]
        # Q/K/V are already sharded by head by the streaming attention path.
        metadata = self.attention._with_kv_cache_dtype(None)
        if proxy_tokens == 0 and used == q.shape[0]:
            output = self.attention._run_local_attention(q[None], keys[None], values[None], metadata)[0]
        else:
            output = torch.zeros_like(q)
            if proxy_tokens:
                # Proxy queries attend to history and the current proxy rows.
                proxy_key_end = keys.shape[0] - (used - proxy_tokens)
                output[:proxy_tokens] = self.attention._run_local_attention(
                    q[None, :proxy_tokens], keys[None, :proxy_key_end], values[None, :proxy_key_end], metadata
                )[0]
            output[proxy_tokens:used] = self.attention._run_local_attention(
                q[None, proxy_tokens:used], keys[None], values[None], metadata
            )[0]
        if context.mode is StreamMode.CLEAN_COMMIT:
            context.cache.stage(self.layer_index)
        return output


def generator(device: torch.device | str, *parts: int | str) -> torch.Generator:
    digest = hashlib.sha256("_".join(str(part) for part in parts).encode()).hexdigest()
    return torch.Generator(device=device).manual_seed(int(digest, 16) % (2**63))


def euler_step(
    state: torch.Tensor, velocity: torch.Tensor, sigma: torch.Tensor, next_sigma: torch.Tensor
) -> torch.Tensor:
    # Compute x0 from the BF16-rounded input and keep the FP32 state for the residual.
    time = 1.0 - sigma.float()
    x0 = state.to(torch.bfloat16).float() + (1.0 - time) * velocity
    current = sigma.reshape((1,) * state.ndim)
    following = next_sigma.reshape((1,) * state.ndim)
    epsilon = (state - (1.0 - current) * x0) / current
    return ((1.0 - following) * x0 + following * epsilon).to(state.dtype)


@dataclass
class _Frame:
    proxy: torch.Tensor
    proxy_noise: torch.Tensor
    noise: torch.Tensor
    clean_noise: torch.Tensor
    clean: torch.Tensor | None = None


class CausalSession:
    def __init__(
        self,
        model: MiniMaxH3DiTModel,
        *,
        features: torch.Tensor,
        tags: torch.Tensor,
        image: torch.Tensor,
        seed: int,
        ulysses: int,
        fuse_proxy_prefill: bool = False,
        recent_latents: int = DEFAULT_RECENT_LATENTS,
        paired_windows: bool = False,
    ) -> None:
        self.model = model
        self.device = image.device
        self.features = features.to(self.device)
        self.tags = tags.to(self.device)
        self.image = image
        self.seed = seed
        self.ulysses = ulysses
        self.fuse_proxy_prefill = fuse_proxy_prefill
        self._proxy_prefill_start: int | None = None
        self.image_noise = torch.randn(image.shape, generator=generator("cpu", seed, "first_frame", "static")).to(
            self.device
        )
        sigmas = torch.arange(1, 0, -0.25, dtype=torch.float64, device=self.device)
        self.sigmas = torch.cat((12 * sigmas / (1 + 11 * sigmas), sigmas.new_zeros(1)))
        self._context_time = torch.tensor(0.999, dtype=torch.float32, device=self.device)
        height, width = image.shape[-2:]
        area = (height * width) ** 0.5
        self.spatial = torch.stack(
            torch.meshgrid(_axis_from_sqrt_area(height, 2, area), _axis_from_sqrt_area(width, 2, area), indexing="ij"),
            dim=-1,
        ).reshape(-1, 2)
        self.planner = WindowPlanner(recent_latents=recent_latents, paired_windows=paired_windows)
        self.frames: dict[int, _Frame] = {}
        self.handles: list[tuple[int | None, SegmentHandle]] = []
        self.shift = 0.0
        self.source_clip = 0
        self._rope_cache: tuple[tuple[object, ...], torch.Tensor, torch.Tensor] | None = None

    @property
    def sigmas(self) -> torch.Tensor:
        return self._sigmas

    @sigmas.setter
    def sigmas(self, value: torch.Tensor) -> None:
        self._sigmas = value
        self._sigmas_cpu = tuple(float(item) for item in value.tolist())

    def append(self, proxy: torch.Tensor, *, eos: bool, paired_packet: bool = False) -> tuple[Window, ...]:
        expected = 2 if eos or paired_packet else 5
        if proxy.shape != (self.image.shape[0], expected, *self.image.shape[-2:]):
            raise ValueError(f"Unexpected encoded proxy shape: {tuple(proxy.shape)}")
        start = self.planner.available
        plans = self.planner.append(eos=eos, paired_packet=paired_packet)
        if paired_packet:
            while proxy.shape[1]:
                clip, offset = divmod(start, 5)
                count = min(proxy.shape[1], 5 - offset)
                self._store_proxy(proxy[:, :count], start, clip=clip, offset=offset, noise_frames=5)
                proxy = proxy[:, count:]
                start += count
        else:
            self._store_proxy(proxy, start, clip=self.source_clip, offset=0, noise_frames=expected)
            self.source_clip += 1
        return plans

    def _store_proxy(self, proxy: torch.Tensor, start: int, *, clip: int, offset: int, noise_frames: int) -> None:
        shape = (proxy.shape[0], noise_frames, *proxy.shape[2:])
        proxy_noise = torch.randn(shape, generator=generator("cpu", self.seed, "proxy", clip)).to(self.device)
        rng = generator(self.device, self.seed, "cwm_rgb", 0, clip)
        noise = torch.randn(shape, device=self.device, generator=rng)
        clean_noise = torch.randn(shape, device=self.device, generator=rng)
        for index in range(proxy.shape[1]):
            row = slice(offset + index, offset + index + 1)
            self.frames[start + index] = _Frame(
                proxy[:, index : index + 1], proxy_noise[:, row], noise[:, row], clean_noise[:, row]
            )

    def prepare(self, cache: ARDiffusionSegmentedKVState, window: Window) -> torch.Tensor:
        if window.start:
            shift = window.rope_shift_blocks * _video_t_span(5)
            if not self.handles or shift != self.shift:
                self.shift = shift
                self._forward(cache, (0,), static=True, commit=True, prefix=True)
            if window.start == 9:
                self._forward(cache, tuple(range(window.recent_start, window.start)), commit=True)
            recent = [
                (index, handle) for index, handle in self.handles if index is None or index >= window.recent_start
            ]
            cache.retain([handle for _, handle in recent])
            self.handles = recent
            if not self.fuse_proxy_prefill:
                self._forward(cache, tuple(range(window.start, window.stop)), video=False, commit=True)
        return torch.cat([self.frames[index].noise for index in range(window.start, window.stop)], dim=1)

    def predict(
        self, cache: ARDiffusionSegmentedKVState, window: Window, latents: torch.Tensor, step: int
    ) -> torch.Tensor:
        fuse_proxy = self.fuse_proxy_prefill and window.start > 0 and self._proxy_prefill_start != window.start
        if fuse_proxy and step != 0:
            raise RuntimeError("Invoker-Render proxy prefill requires the first denoise step")
        logits = self._forward(
            cache,
            tuple(range(window.start, window.stop)),
            static=window.start == 0,
            proxies=window.start == 0 or fuse_proxy,
            latents=latents,
            sigma=self.sigmas[step],
            sigma_float=self._sigmas_cpu[step],
            commit=fuse_proxy,
            fuse_proxy=fuse_proxy,
        )
        if fuse_proxy:
            self._proxy_prefill_start = window.start
        channels, frames, height, width = latents.shape
        return minimax_h3_unpatchify_video_tokens(
            logits, latent_shape=(frames, height // 2, width // 2, channels), patch_size=(1, 2, 2)
        )[0]

    def commit(self, cache: ARDiffusionSegmentedKVState, window: Window, latents: torch.Tensor) -> None:
        if not bool(torch.isfinite(latents).all()):
            raise RuntimeError("Invoker-Render generated nonfinite latents")
        positions = tuple(range(window.start, window.stop))
        for i, index in enumerate(positions):
            # Detach a contiguous single-latent copy so retained history does not pin the whole window tensor.
            self.frames[index].clean = latents[:, i : i + 1].detach().clone()
        if window.start and not window.eos:
            start = max(1, window.stop - 12)
            self._forward(cache, positions, proxies=False, commit=True, retain_start=start)
        start = max(1, window.stop - 12)
        self.frames = {index: frame for index, frame in self.frames.items() if index == 0 or index >= start}

    def _forward(
        self,
        cache: ARDiffusionSegmentedKVState,
        positions: tuple[int, ...],
        *,
        static: bool = False,
        proxies: bool = True,
        video: bool = True,
        commit: bool = False,
        prefix: bool = False,
        retain_start: int | None = None,
        latents: torch.Tensor | None = None,
        sigma: torch.Tensor | None = None,
        sigma_float: float | None = None,
        fuse_proxy: bool = False,
    ) -> torch.Tensor:
        rows, tags, rope = [], [], []
        image_rows, text_rows, output_rows = [], [], []
        target_spans: list[tuple[int, int]] = []
        has_context_time = False
        segments: list[tuple[int | None, int]] = []
        text_len = len(self.features)
        cursor = 0
        target_time = None if sigma is None else (1.0 - sigma.float())
        context_time = self._context_time

        def indices(count: int) -> torch.Tensor:
            return torch.arange(cursor, cursor + count, device=self.device)

        def add(value: torch.Tensor, noise: torch.Tensor, position: int, origin: float, *, target: bool = False):
            nonlocal cursor, has_context_time
            value = minimax_h3_patchify_video_latent(value[None], patch_size=(1, 2, 2)).to(torch.bfloat16)
            count = value.shape[0]
            if target:
                assert target_time is not None
                rows.append(value.float())
                output_rows.append(indices(count))
                target_spans.append((cursor, cursor + count))
            else:
                has_context_time = True
                epsilon = minimax_h3_patchify_video_latent(noise[None], patch_size=(1, 2, 2)).to(torch.bfloat16)
                rows.append(context_time.expand(count, 1) * value + (1 - context_time.expand(count, 1)) * epsilon)
            tags.append(torch.zeros(count, dtype=torch.long, device=self.device))
            time_pos = origin + position // 5 * _video_t_span(5) + _video_t_grid(5, 0.0)[position % 5]
            rope.append(torch.cat((self.spatial.new_full((count, 1), time_pos), self.spatial), dim=1))
            image_rows.append(indices(count))
            cursor += count

        if static:
            has_context_time = True
            rows.append(torch.zeros(text_len, self.image.shape[0] * 4, device=self.device))
            tags.append(self.tags)
            text_rows.append(indices(text_len))
            pos = torch.zeros(text_len, 3, dtype=torch.float64)
            pos[:, 0] = torch.arange(text_len, dtype=torch.float64) + self.shift
            rope.append(pos)
            cursor += text_len
            add(self.image, self.image_noise, 0, text_len + self.shift)
        for offset, index in enumerate(positions):
            previous = cursor
            frame = self.frames[index]
            if proxies:
                add(frame.proxy, frame.proxy_noise, index, text_len)
            if video and not fuse_proxy:
                value = frame.clean if latents is None else latents[:, offset : offset + 1]
                if value is None:
                    raise RuntimeError("Missing Invoker-Render clean video history")
                add(value, frame.clean_noise, index, text_len, target=latents is not None)
            if not prefix:
                segments.append((index, cursor - previous))
        if prefix:
            segments.append((None, cursor))
        proxy_tokens = cursor if fuse_proxy else 0
        if fuse_proxy:
            assert latents is not None
            for offset, index in enumerate(positions):
                add(latents[:, offset : offset + 1], self.frames[index].clean_noise, index, text_len, target=True)
        used = cursor
        padding = (-used) % self.ulysses if self.ulysses > 1 else 0
        if padding:
            has_context_time = True
            rows.append(rows[0].new_zeros(padding, rows[0].shape[-1]))
            tags.append(torch.full((padding,), -1, device=self.device, dtype=torch.long))
            rope.append(torch.zeros(padding, 3, dtype=torch.float64))
        total_len = used + padding
        empty = torch.empty(0, device=self.device, dtype=torch.long)
        image_ids = torch.cat(image_rows) if image_rows else empty
        outputs = torch.cat(output_rows) if output_rows else empty
        if not target_spans:
            unique = context_time.reshape(1)
            inverse = torch.zeros(total_len, dtype=torch.long, device=self.device)
        elif not has_context_time:
            assert target_time is not None
            unique = target_time.reshape(1)
            inverse = torch.zeros(total_len, dtype=torch.long, device=self.device)
        else:
            assert target_time is not None
            t_val = (1.0 - sigma_float) if sigma_float is not None else float(target_time.item())
            if abs(t_val - 0.999) < 1e-7:
                unique = context_time.reshape(1)
                inverse = torch.zeros(total_len, dtype=torch.long, device=self.device)
            elif t_val < 0.999:
                unique = torch.stack((target_time, context_time))
                inverse = torch.ones(total_len, dtype=torch.long, device=self.device)
                for start_row, stop_row in target_spans:
                    inverse[start_row:stop_row] = 0
            else:
                unique = torch.stack((context_time, target_time))
                inverse = torch.zeros(total_len, dtype=torch.long, device=self.device)
                for start_row, stop_row in target_spans:
                    inverse[start_row:stop_row] = 1
        offsets = (0, used, used + padding) if padding else (0, used)
        staged_tokens = proxy_tokens or used
        cache.prepare_layer_views(staged_tokens, used - staged_tokens)
        pending = cache.begin_commit([count for _, count in segments]) if commit else ()
        context = _CausalContext(
            cache,
            StreamMode.CLEAN_COMMIT if commit else StreamMode.NOISY,
            empty,
            image_ids,
            used + padding,
            media_span=(0, used),
            read_history=not prefix,
            proxy_tokens=proxy_tokens,
        )
        rope_key = (
            positions,
            static,
            self.shift if static else 0.0,
            bool(proxies and video and not fuse_proxy),
            fuse_proxy,
            padding,
        )
        rope_table: torch.Tensor | None = None
        if self._rope_cache is not None and self._rope_cache[0] == rope_key:
            img_position_ids, rope_table = self._rope_cache[1], self._rope_cache[2]
        else:
            img_position_ids = torch.cat(rope)[None].to(self.device)
            if isinstance(self.model, MiniMaxH3DiTModel):
                rope_table = self.model.prepare_rope_table(img_position_ids, seq_len=total_len)
                self._rope_cache = (rope_key, img_position_ids, rope_table)
        model_kwargs = {
            "x": torch.cat(rows)[None],
            "audio_x": rows[0].new_zeros(1, used + padding, self.model.arch.audio_latents_dim),
            "img_position_ids": img_position_ids,
            "unique_timesteps": unique,
            "inverse_indices": inverse,
            "token_tags": torch.cat(tags),
            "prompt_embeds": self.features if static else self.features[:0],
            "img_pos_info": {"position_ids": image_ids},
            "text_pos_info": {"position_ids": text_rows[0] if text_rows else empty},
            "audio_pos_info": {"position_ids": empty},
            "img_pos_for_infer_output_info": {"position_ids": outputs},
            "update_mask": torch.ones(outputs.numel(), dtype=torch.bool, device=self.device),
            "packed_seq_params": {
                "cu_seqlens_q": torch.tensor(offsets, dtype=torch.int32, device=self.device),
                "cu_seqlens_q_host": offsets,
                "max_seqlen_q": used,
            },
            "refiner_packed_seq_params": {
                "cu_seqlens_q": torch.tensor((0, text_len if static else 0), dtype=torch.int32, device=self.device),
                "max_seqlen_q": text_len if static else 0,
            },
        }
        if rope_table is not None:
            model_kwargs["rope_table"] = rope_table
        try:
            with stream_context(context):
                logits, _ = self.model(**model_kwargs)
            if commit:
                new = [(index, handle) for (index, _), handle in zip(segments, pending, strict=True)]
                if prefix:
                    retained = new + [(index, handle) for index, handle in self.handles if index is not None]
                else:
                    retained = self.handles + new
                if retain_start is not None:
                    retained = [(index, handle) for index, handle in retained if index is None or index >= retain_start]
                cache.commit(retain=[handle for _, handle in retained])
                self.handles = retained
        except BaseException:
            if commit:
                cache.rollback()
            raise
        return logits
