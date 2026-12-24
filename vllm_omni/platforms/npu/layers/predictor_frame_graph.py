# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""One NPU graph for all residual codebooks of one Qwen3-TTS frame.

The per-step graphs replay the predictor once per codebook and return to
Python to sample and write the next embedding. This graph runs all 15 steps
in one replay, with top-k Gumbel sampling and optional frame-local KV reuse.
"""

from __future__ import annotations

import torch
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

logger = init_logger(__name__)


@triton.jit
def _topk_gumbel_embed_kernel(
    vals_ptr,  # [B, K]
    idx_ptr,  # [B, K] int64
    gumbel_ptr,  # [B, S, K] float32 (precomputed log(-log(u)))
    codes_ptr,  # [B, G] int64
    emb_ptr,  # [V, H] bf16/fp16
    proj_ptr,  # [B_max, P_seq, H] bf16/fp16
    inv_temp,
    step,
    S_steps,
    G_groups,
    P_seq,
    K: tl.constexpr,
    BK: tl.constexpr,
    H: tl.constexpr,
    HAS_EMBED: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BK)
    km = k < K
    v = tl.load(vals_ptr + b * K + k, mask=km, other=-float("inf")).to(tl.float32)
    g = tl.load(gumbel_ptr + (b * S_steps + (step - 1)) * K + k, mask=km, other=0.0).to(tl.float32)
    score = tl.where(km, v * inv_temp - g, -float("inf"))
    best_s = tl.max(score, axis=0)
    best_k = tl.minimum(tl.min(tl.where(km & (score == best_s), k, BK), axis=0), K - 1)
    code = tl.load(idx_ptr + b * K + best_k).to(tl.int64)
    tl.store(codes_ptr + b * G_groups + step, code)
    if HAS_EMBED:
        h = tl.arange(0, H)
        e = tl.load(emb_ptr + code * H + h)
        tl.store(proj_ptr + (b * P_seq + (step + 1)) * H + h, e)


class PredictorFrameGraph:
    """Fixed batch, top-k and temperature. The caller owns the real rows."""

    def __init__(self, predictor, batch: int, top_k: int, inv_temperature: float) -> None:
        self.predictor = predictor
        self.batch = batch
        self.top_k = int(top_k)
        self.inv_temperature = float(inv_temperature)
        self.steps = int(predictor._num_groups) - 1
        weight = next(predictor.model.parameters())
        self.device = weight.device
        vocab = int(predictor.config.vocab_size)
        self.sampler = None
        if predictor._fused_sampling and HAS_TRITON and 0 < vocab <= 4096 and 0 <= top_k <= vocab:
            from vllm_omni.platforms.npu.layers.code_predictor_sampling import sample_topk_gumbel

            self.sampler = sample_topk_gumbel
        self.use_compact_topk_gumbel = self.sampler is None and self.top_k > 0
        self.uniforms = torch.full(
            (batch, self.steps, self.top_k if self.use_compact_topk_gumbel else vocab),
            0.5,
            device=self.device,
            dtype=torch.float32,
        )
        self._proj_embeds = [
            predictor.small_to_mtp_projection(emb.weight.to(weight.dtype)).contiguous()
            for emb in predictor._codec_embeds_list
        ]
        self.codes = torch.empty(batch, predictor._num_groups, device=self.device, dtype=torch.long)
        self.graph: torch.npu.NPUGraph | None = None
        self.kv_caches = None
        self.cached_steps = []
        if predictor._kv_requested:
            model = predictor.model
            capacity = self.steps + 1
            self.kv_caches = [
                tuple(
                    torch.zeros(
                        batch,
                        layer.self_attn.num_kv_heads,
                        capacity,
                        layer.self_attn.head_dim,
                        device=self.device,
                        dtype=weight.dtype,
                    )
                    for _ in range(2)
                )
                for layer in model.layers
            ]
            cos_all = model.rotary_emb.cos_cached.to(device=self.device, dtype=weight.dtype)
            sin_all = model.rotary_emb.sin_cached.to(device=self.device, dtype=weight.dtype)
            for step in range(1, self.steps + 1):
                begin = 0 if step == 1 else step
                positions = torch.arange(begin, step + 1, device=self.device)
                mask = torch.arange(capacity, device=self.device)[None, :] <= positions[:, None]
                if not predictor.model.layers[0].self_attn.use_npu_native_gqa:
                    add_mask = torch.where(mask, 0.0, torch.finfo(weight.dtype).min).to(weight.dtype)
                    step_mask = add_mask[None, None, None, :, :]
                else:
                    step_mask = mask[None, None, :, :]
                if step == 1:
                    step_pos_emb = (
                        cos_all[begin : step + 1].unsqueeze(0).expand(batch, -1, -1).contiguous(),
                        sin_all[begin : step + 1].unsqueeze(0).expand(batch, -1, -1).contiguous(),
                    )
                    step_pos_int = None
                else:
                    step_pos_emb = (
                        cos_all[step].contiguous(),
                        sin_all[step].contiguous(),
                    )
                    step_pos_int = step
                self.cached_steps.append(
                    (begin, positions, positions[None, :].expand(batch, -1), step_mask, step_pos_emb, step_pos_int)
                )

    def compute(self) -> torch.Tensor:
        predictor = self.predictor
        proj = predictor._proj_buf
        pos = predictor._bucket_pos_ids[self.batch]
        forward = predictor._compiled_model_fwd
        heads = predictor._lm_heads_list
        embeds = self._proj_embeds
        codes = self.codes
        gumbel_noise = None if self.sampler is not None else torch.log(-torch.log(self.uniforms))
        for step in range(1, self.steps + 1):
            if self.kv_caches is None:
                hidden = forward(proj[: self.batch], pos)
                current = hidden[:, step, :]
            else:
                begin, writes, positions, mask, pos_emb, step_pos_int = self.cached_steps[step - 1]
                hidden = predictor.model.forward_cached(
                    proj[: self.batch, begin : step + 1, :],
                    positions,
                    self.kv_caches,
                    writes,
                    mask,
                    position_embeddings=pos_emb,
                    step_pos=step_pos_int,
                )
                current = hidden[:, -1, :]
            logits = heads[step - 1](current)
            if self.sampler is not None:
                draw = self.uniforms[:, step - 1, :]
                code = self.sampler(logits, draw, self.top_k, self.inv_temperature).squeeze(-1)
            else:
                assert gumbel_noise is not None
                if self.use_compact_topk_gumbel:
                    vals, idx = logits.topk(self.top_k, dim=-1)
                    if HAS_TRITON and self.top_k <= 128 and (proj.shape[-1] & (proj.shape[-1] - 1)) == 0:
                        has_emb = step < self.steps
                        emb_tbl = embeds[step - 1] if has_emb else embeds[0]
                        _topk_gumbel_embed_kernel[(self.batch,)](
                            vals,
                            idx,
                            gumbel_noise,
                            codes,
                            emb_tbl,
                            proj,
                            self.inv_temperature,
                            step,
                            self.steps,
                            int(predictor._num_groups),
                            int(proj.shape[1]),
                            K=self.top_k,
                            BK=triton.next_power_of_2(self.top_k),
                            H=int(proj.shape[-1]),
                            HAS_EMBED=has_emb,
                        )
                        continue
                    best = (vals.float() * self.inv_temperature - gumbel_noise[:, step - 1, :]).argmax(
                        dim=-1, keepdim=True
                    )
                    code = idx.gather(1, best).squeeze(-1)
                elif self.top_k > 0:
                    vals, idx = logits.topk(self.top_k, dim=-1)
                    g_k = gumbel_noise[:, step - 1, :].gather(1, idx)
                    best = (vals.float() * self.inv_temperature - g_k).argmax(dim=-1, keepdim=True)
                    code = idx.gather(1, best).squeeze(-1)
                else:
                    code = (logits.float() * self.inv_temperature - gumbel_noise[:, step - 1, :]).argmax(dim=-1)
            codes[:, step] = code
            if step < self.steps:
                proj[: self.batch, step + 1, :] = torch.nn.functional.embedding(code, embeds[step - 1])
        return codes

    @torch.inference_mode()
    def capture(self) -> None:
        stream = torch.npu.Stream(device=self.device)
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(2):
                self.compute()
        torch.npu.current_stream().wait_stream(stream)
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, stream=stream):
            self.compute()

    @torch.inference_mode()
    def run(self, uniforms: torch.Tensor) -> torch.Tensor:
        if self.use_compact_topk_gumbel and uniforms.shape[-1] > self.top_k:
            self.uniforms[: uniforms.shape[0]].copy_(uniforms[:, :, : self.top_k])
        else:
            self.uniforms[: uniforms.shape[0]].copy_(uniforms)
        assert self.graph is not None
        self.graph.replay()
        return self.codes


def capture_predictor_frame_graphs(predictor, top_k: int, temperature: float) -> dict[int, PredictorFrameGraph]:
    """Capture one graph per already-warmed batch bucket. Empty on failure."""
    if temperature <= 0 or top_k < 0:
        return {}
    graphs: dict[int, PredictorFrameGraph] = {}
    inv_temperature = 1.0 / temperature
    prev_internal_format: bool | None = None
    try:
        try:
            import torch_npu

            prev_internal_format = torch.npu.config.allow_internal_format
            torch.npu.config.allow_internal_format = True
            for mod in (*predictor.model.layers, *predictor._lm_heads_list):
                for sub in mod.modules():
                    w = getattr(sub, "weight", None)
                    if isinstance(w, torch.Tensor) and w.ndim == 2 and w.device.type == "npu":
                        if w.shape[0] % 16 == 0 and w.shape[1] % 16 == 0:
                            w.data = torch_npu.npu_format_cast(w.data, 29)
        except (ImportError, RuntimeError):
            logger.debug("Skipping FRACTAL_NZ cast for predictor frame graphs", exc_info=True)
        for batch in predictor._bucket_sizes:
            graph = PredictorFrameGraph(predictor, batch, top_k, inv_temperature)
            graph.capture()
            graphs[batch] = graph
    except Exception:
        logger.warning("Qwen3-TTS predictor frame graph capture failed; keeping per-step graphs", exc_info=True)
        for graph in graphs.values():
            if graph.graph is not None:
                graph.graph.reset()
        return {}
    finally:
        if prev_internal_format is not None:
            torch.npu.config.allow_internal_format = prev_internal_format
    logger.info(
        "Qwen3-TTS predictor frame graphs captured for batches %s (top_k=%d, temperature=%s)",
        sorted(graphs),
        top_k,
        temperature,
    )
    return graphs
