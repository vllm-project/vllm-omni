# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU parity checks for compact first-frame conditioning in Wan TI2V."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

import vllm_omni.diffusion.models.wan2_2.ti2v_modulation as modulation
import vllm_omni.diffusion.models.wan2_2.wan2_2_transformer as wan
from tests.diffusion.models.wan2_2.conftest import noop_progress_bar
from vllm_omni.diffusion.layers.custom_op import CustomOp
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v import Wan22I2VPipeline
from vllm_omni.diffusion.models.wan2_2.ti2v_modulation import (
    indexed_adaln,
    indexed_gate,
    ti2v_indexed_adaln_enabled,
    ti2v_modulation_spans,
    ti2v_table,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _Attention(nn.Module):
    def forward(self, x, *args):
        return x.tanh()


@pytest.mark.parametrize("pipeline_cls", [Wan22Pipeline, Wan22I2VPipeline])
@pytest.mark.parametrize("enabled, image", [(False, True), (True, True), (True, False)])
def test_ti2v_cfg_routing(pipeline_cls, enabled, image):
    latents = torch.zeros(1, 4, 3, 4, 6)
    mask = torch.ones(1, 1, 3, 4, 6)
    mask[:, :, 0] = 0
    config = SimpleNamespace(additional_config={"wan_ti2v_indexed_adaln": True} if enabled else {})
    pipeline = SimpleNamespace(
        ti2v_indexed_adaln=ti2v_indexed_adaln_enabled(config),
        expand_timesteps=image or pipeline_cls is Wan22Pipeline,
        transformer=nn.Identity(),
        transformer_config=SimpleNamespace(patch_size=(1, 2, 2)),
        is_dmd=False,
        progress_bar=noop_progress_bar,
        _sync_pp_send=Mock(),
        record_denoise_step=Mock(),
        predict_noise_maybe_with_cfg=Mock(return_value=latents),
        scheduler_step_maybe_with_cfg=Mock(return_value=latents),
    )
    if pipeline_cls is Wan22Pipeline:
        kwargs = {"latent_condition": latents if image else None}
    else:
        kwargs = {"condition": latents, "image_embeds": None}
    pipeline_cls.diffuse(
        pipeline,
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


def _make_ti2v_transformer(monkeypatch, parallel_config=None):
    monkeypatch.setattr(wan, "Conv3dLayer", nn.Conv3d)
    monkeypatch.setattr(wan, "WanSelfAttention", lambda **kwargs: _Attention())
    monkeypatch.setattr(wan, "WanCrossAttention", lambda **kwargs: _Attention())
    monkeypatch.setattr(wan, "WanFeedForward", lambda **kwargs: nn.SiLU())
    monkeypatch.setattr(wan, "is_pipeline_first_stage", lambda: True)
    monkeypatch.setattr(wan, "is_pipeline_last_stage", lambda: True)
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
        layer_pp_world=1,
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
