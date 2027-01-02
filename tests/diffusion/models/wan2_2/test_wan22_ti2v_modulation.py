# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU parity checks for compact first-frame conditioning in Wan TI2V."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml
from torch import nn

import vllm_omni.diffusion.attention.selector as selector
import vllm_omni.diffusion.distributed.parallel_state as parallel_state
import vllm_omni.diffusion.hooks.sequence_parallel as sp
import vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 as wan_pipeline
import vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v as i2v_pipeline
import vllm_omni.diffusion.models.wan2_2.ti2v_modulation as modulation
import vllm_omni.diffusion.models.wan2_2.wan2_2_transformer as wan
from tests.diffusion.models.wan2_2.conftest import noop_progress_bar
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.diffusion.attention.parallel import ulysses
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig
from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context
from vllm_omni.diffusion.layers.custom_op import CustomOp
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v import Wan22I2VPipeline
from vllm_omni.diffusion.models.wan2_2.ti2v_modulation import (
    indexed_adaln,
    indexed_gate,
    ti2v_modulation_spans,
    ti2v_table,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _Attention(nn.Module):
    def forward(self, x, *args):
        return x.tanh()


@pytest.mark.parametrize("pipeline_cls", [Wan22Pipeline, Wan22I2VPipeline])
@pytest.mark.parametrize("enabled, image", [(False, True), (True, True), (True, False)])
def test_ti2v_cfg_routing(monkeypatch, tmp_path, pipeline_cls, enabled, image):
    latents = torch.zeros(1, 4, 3, 4, 6)
    mask = torch.ones(1, 1, 3, 4, 6)
    mask[:, :, 0] = 0
    deploy = tmp_path / "wan.yaml"
    extras = {"additional_config": {"wan_ti2v_indexed_adaln": True}} if enabled else {}
    deploy.write_text(yaml.safe_dump({"stages": [{"stage_id": 0, "engine_extras": extras}]}))
    stage = load_deploy_config(deploy).stages[0]
    config = OmniDiffusionConfig.from_kwargs(model=str(tmp_path), **stage.engine_extras)
    (tmp_path / "model_index.json").write_text('{"expand_timesteps": true}')
    module = wan_pipeline if pipeline_cls is Wan22Pipeline else i2v_pipeline
    monkeypatch.setattr(module, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(module, "prefetch_subfolders", Mock())
    monkeypatch.setattr(module, "from_pretrained_with_prefetch", Mock(return_value=nn.Identity()))
    monkeypatch.setattr(module, "load_transformer_config", Mock(return_value={}))
    monkeypatch.setattr(wan_pipeline, "load_wan_vae_scale_factors", Mock(return_value=(4, 8)))
    transformer = nn.Identity()
    transformer.config = SimpleNamespace(patch_size=(1, 2, 2))
    monkeypatch.setattr(pipeline_cls, "_create_transformer", Mock(return_value=transformer))
    monkeypatch.setattr(pipeline_cls, "setup_diffusion_pipeline_profiler", Mock())
    pipeline = pipeline_cls(od_config=config)
    assert pipeline.ti2v_indexed_adaln is enabled
    if pipeline_cls is Wan22I2VPipeline:
        pipeline.expand_timesteps = image
    pipeline.progress_bar = noop_progress_bar
    pipeline._sync_pp_send = Mock()
    pipeline.record_denoise_step = Mock()
    pipeline.predict_noise_maybe_with_cfg = Mock(return_value=latents)
    pipeline.scheduler_step_maybe_with_cfg = Mock(return_value=latents)
    if pipeline_cls is Wan22Pipeline:
        kwargs = {"latent_condition": latents if image else None}
    else:
        kwargs = {"condition": latents, "image_embeds": None}
    pipeline.diffuse(
        latents=latents,
        timesteps=torch.tensor([700]),
        prompt_embeds=torch.randn(1, 4, 8),
        negative_prompt_embeds=torch.randn(1, 4, 8),
        guidance_low=4.0,
        guidance_high=4.0,
        boundary_timestep=None,
        dtype=latents.dtype,
        attention_kwargs={},
        first_frame_mask=mask,
        **kwargs,
    )
    call = pipeline.predict_noise_maybe_with_cfg.call_args.kwargs
    for branch in ("positive_kwargs", "negative_kwargs"):
        assert call[branch].get("ti2v_indexed_adaln", False) is (enabled and image)
        if image:
            assert call[branch]["timestep"].tolist() == [[0] * 6 + [700] * 12]


def _make_ti2v_transformer(monkeypatch, parallel_config=None, pp_rank=0):
    monkeypatch.setattr(wan, "Conv3dLayer", nn.Conv3d)
    monkeypatch.setattr(wan, "WanSelfAttention", lambda **kwargs: _Attention())
    monkeypatch.setattr(wan, "WanCrossAttention", lambda **kwargs: _Attention())
    monkeypatch.setattr(wan, "WanFeedForward", lambda **kwargs: nn.SiLU())
    monkeypatch.setattr(wan, "is_pipeline_first_stage", lambda: pp_rank == 0)
    monkeypatch.setattr(wan, "is_pipeline_last_stage", lambda: True)
    if pp_rank == 0:
        config = SimpleNamespace(parallel_config=parallel_config)
        ctx = SimpleNamespace(omni_diffusion_config=config, sp_original_seq_len=None, sp_padding_size=0)
        monkeypatch.setattr(wan, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(CustomOp, "dispatch_forward", lambda self: self.forward_native)
    torch.manual_seed(42)
    return wan.WanTransformer3DModel(
        num_attention_heads=2,
        attention_head_dim=16,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        freq_dim=16,
        num_layers=2,
        layer_pp_world=pp_rank + 1,
        layer_pp_rank=pp_rank,
        rope_max_seq_len=16,
    )


@pytest.mark.parametrize("frames", [1, 3])
@pytest.mark.parametrize("dtype,npu_path", [(torch.float32, False), (torch.bfloat16, False), (torch.bfloat16, True)])
@torch.no_grad()
def test_ti2v_compact_projection_matches_dense(monkeypatch, frames, dtype, npu_path):
    model = _make_ti2v_transformer(monkeypatch).to(dtype)
    if npu_path:
        monkeypatch.setattr(modulation, "_is_npu_bf16", lambda x: True)
    projected = []
    model.condition_embedder.time_proj.register_forward_hook(
        lambda module, inputs, output: projected.append(output.shape)
    )
    latents = torch.randn(2, 4, frames, 4, 6, dtype=dtype)
    text = torch.randn(2, 5, 16, dtype=dtype)
    times = torch.tensor([[901.5], [127.0]]).repeat(1, frames * 6)
    times[:, :6] = 0
    dense = model(latents, times, text, return_dict=False)[0]
    compact = model(latents, times, text, return_dict=False, ti2v_indexed_adaln=True)[0]
    assert projected == [(2, frames * 6, 6 * 32), (16 if npu_path else 2 * 2, 6 * 32)]
    torch.testing.assert_close(compact, dense)


@torch.no_grad()
def test_ti2v_rope_cache_tracks_grid_and_dtype(monkeypatch):
    model = _make_ti2v_transformer(monkeypatch)
    rope_calls = Mock(return_value=None)
    model.rope.register_forward_hook(rope_calls)
    embeddings = []
    model.blocks[0].attn1.register_forward_pre_hook(lambda module, args: embeddings.append(args[1]))

    def run(grid, dtype=torch.float32):
        frames, height, width = grid
        latents = torch.randn(1, 4, frames, 2 * height, 2 * width, dtype=dtype)
        times = torch.full((1, frames * height * width), 700)
        times[:, : height * width] = 0
        text = torch.randn(1, 5, 16, dtype=dtype)
        model(latents, times, text, return_dict=False, ti2v_indexed_adaln=True)
        assert all(t.dtype == dtype for t in embeddings[-1])

    run((2, 1, 3))
    run((2, 1, 3))
    rope_calls.assert_called_once()
    assert embeddings[0] is embeddings[1]
    run((2, 3, 1))
    assert not torch.equal(embeddings[1][0], embeddings[2][0])
    run((3, 2, 1))
    model.to(torch.bfloat16)
    run((3, 2, 1), torch.bfloat16)
    assert rope_calls.call_count == 4


@pytest.mark.parametrize("indexed,graph,compiling", [(False, False, False), (True, True, False), (True, False, True)])
@torch.no_grad()
def test_ti2v_rope_cache_bypass(monkeypatch, indexed, graph, compiling):
    model = _make_ti2v_transformer(monkeypatch)
    rope_calls = Mock(return_value=None)
    model.rope.register_forward_hook(rope_calls)
    latents = torch.randn(1, 4, 2, 2, 2)
    text = torch.randn(1, 5, 16)
    model(latents, torch.tensor([[0, 800]]), text, return_dict=False, ti2v_indexed_adaln=True)
    wan.get_forward_context().omni_diffusion_config.diffusion_use_graph = graph
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    for step in (700, 600):
        model(latents, torch.tensor([[0, step]]), text, return_dict=False, ti2v_indexed_adaln=indexed)
    assert rope_calls.call_count == 3


@pytest.mark.parametrize("rank", [0, 1])
@torch.no_grad()
def test_ti2v_single_token_sp_matches_dense_shard(monkeypatch, rank):
    config = SimpleNamespace(sequence_parallel_size=2, mask_sp_padding=False)
    model = _make_ti2v_transformer(monkeypatch, config)
    monkeypatch.setattr(wan, "get_sequence_parallel_rank", lambda: rank)

    def shard(tensor):
        return torch.cat((tensor, torch.zeros_like(tensor)), dim=1).chunk(2, dim=1)[rank]

    model._sp_shard_point.register_forward_hook(lambda module, args, out: shard(out))
    latents = torch.randn(1, 4, 1, 2, 2)
    times = torch.zeros(1, 1)
    text = torch.randn(1, 5, 16)
    with (
        model.timestep_proj_prepare.register_forward_hook(lambda module, args, out: shard(out)),
        model.output_scale_shift_prepare.register_forward_hook(lambda module, args, out: tuple(map(shard, out))),
    ):
        dense = model(latents, times, text, return_dict=False)[0]
    compact = model(latents, times, text, return_dict=False, ti2v_indexed_adaln=True)[0]
    torch.testing.assert_close(compact, dense)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("mask_padding", [False, True])
@torch.no_grad()
def test_ti2v_sp_cached_rope_on_last_pp_stage(monkeypatch, rank, mask_padding):
    model = _make_ti2v_transformer(monkeypatch, pp_rank=1)
    group = SimpleNamespace(
        world_size=2, ring_world_size=1, rank_in_group=rank, ulysses_group=object(), ulysses_world_size=2
    )
    group.all_gather = lambda x, dim: torch.cat((x, x), dim=dim)
    monkeypatch.setattr(parallel_state, "_SP", group)
    backend = Mock()
    backend.supports_attention_mask.return_value = True
    monkeypatch.setattr(selector, "get_attn_backend_for_capability", Mock(return_value=backend))
    sp.apply_sequence_parallel(model, SequenceParallelConfig(ulysses_degree=2), model._sp_plan)
    parallel = SimpleNamespace(sequence_parallel_size=2, mask_sp_padding=mask_padding)
    config = SimpleNamespace(parallel_config=parallel, diffusion_attention_config=None)
    latents = torch.randn(1, 4, 3, 2, 2)
    intermediate = {"hidden_states": torch.randn(1, 2, 32)}
    text = torch.randn(1, 5, 16)

    def exchange_heads(pg, x, scatter, gather, sync):
        return torch.cat([x.chunk(2, dim=scatter)[group.rank_in_group]] * 2, dim=gather)

    monkeypatch.setenv("VLLM_OMNI_PACKED_QKV", "0")
    monkeypatch.setattr(ulysses.SeqAllToAll4D, "apply", exchange_heads)
    strategy = ulysses.UlyssesParallelAttention(group, 2, 1, False)

    def check_attention(module, args):
        ctx = get_forward_context()
        assert ctx.sp_active and ctx.sp_rank_local_seq_lens_equal
        qkv = args[0].unflatten(-1, (2, 16))
        _, key, _, metadata, _ = strategy.pre_attention(qkv, qkv, qkv, args[2])
        assert key.shape[1] == 4
        if mask_padding:
            assert metadata.attn_mask.tolist() == [[True, True, True, False]]
        else:
            assert metadata.attn_mask is None

    model.blocks[1].attn1.register_forward_pre_hook(check_attention)
    rope_calls = Mock(return_value=None)
    model.rope.register_forward_hook(rope_calls)
    for step, sp_rank, expected_calls in ((700, rank, 1), (600, rank, 1), (500, 1 - rank, 2)):
        group.rank_in_group = sp_rank
        with set_forward_context(omni_diffusion_config=config):
            ctx = get_forward_context()
            ctx.sp_plan_hooks_applied = True
            output = model(
                latents,
                torch.tensor([[0, step, step]]),
                text,
                intermediate_tensors=intermediate,
                return_dict=False,
                ti2v_indexed_adaln=True,
            )[0]
            assert output.shape == latents.shape
            assert (ctx.sp_original_seq_len, ctx.sp_padding_size) == (3, 1)
            assert not ctx.sp_active
            assert rope_calls.call_count == expected_calls


@pytest.mark.parametrize("world_size", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("whole_norm", [False, True])
def test_ti2v_sp_matches_padded_dense_modulation(world_size, whole_norm, monkeypatch):
    monkeypatch.setattr(CustomOp, "dispatch_forward", lambda self: self.forward_native)
    monkeypatch.setattr(modulation, "_is_npu_bf16", lambda x: whole_norm)
    tokens, width = 20, 16
    local = (tokens + world_size - 1) // world_size
    rows = torch.randn(2, 2, 3, width)
    bias = torch.randn(1, 1, 3, width)
    full = rows.index_select(1, torch.tensor([0] * 5 + [1] * 15))
    full = torch.nn.functional.pad(full, (0, 0, 0, 0, 0, world_size * local - tokens))
    norm = wan.AdaLayerNorm(width)
    for rank in range(world_size):
        spans = ti2v_modulation_spans(5, tokens, local, rank)
        table = ti2v_table(rows.flatten(0, 1), spans)
        dense = full[:, rank * local : (rank + 1) * local]
        x = torch.randn(2, local, width)
        y = torch.randn_like(x)
        for offset in (bias, 0):
            scale, shift, gate = (table + offset).unbind(2)
            ds, db, dg = (dense + offset).unbind(2)
            torch.testing.assert_close(indexed_adaln(norm, x, scale, shift, spans), norm(x, ds, db))
            torch.testing.assert_close(indexed_gate(x, y, gate, spans), x + y * dg)


@pytest.mark.parametrize("rows", [2, 4, 6, 16, 18])
def test_ti2v_npu_projection_keeps_representative_rows(monkeypatch, rows):
    monkeypatch.setattr(modulation, "_is_npu_bf16", lambda x: True)
    x = torch.arange(rows * 4, dtype=torch.bfloat16).reshape(rows, 4)
    proj = Mock(side_effect=lambda t: t * 2)
    output = modulation.ti2v_time_projection(proj, x)
    proj.assert_called_once()
    assert proj.call_args.args[0].shape == (max(rows, 16), 4)
    assert torch.equal(output, x * 2)


def test_ti2v_npu_uses_one_norm_call_per_shard(monkeypatch):
    monkeypatch.setattr(modulation, "_is_npu_bf16", lambda x: True)
    x = torch.zeros(2, 7, 8, dtype=torch.bfloat16)
    scale, shift = torch.randn(2, 3, 2, 8, dtype=x.dtype).unbind(2)
    spans = ti2v_modulation_spans(2, 6, 7, 0)
    norm = Mock(return_value=x)
    assert indexed_adaln(norm, x, scale, shift, spans) is x
    norm.assert_called_once()
    inputs, scales, shifts = norm.call_args.args
    assert inputs is x
    indices = torch.tensor([0, 0, 1, 1, 1, 1, 2])
    assert torch.equal(scales, scale.index_select(1, indices))
    assert torch.equal(shifts, shift.index_select(1, indices))
