# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.diffusion.models.minimax_h3.test_minimax_h3_keep_steps import _inputs_kwargs
from tests.diffusion.models.minimax_h3.test_minimax_h3_step_execution import _small_dit, _step_pipeline
from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend
from vllm_omni.diffusion.distributed import parallel_state
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MINIMAX_H3_LASER_INPUT_SCALE, MiniMaxH3Attention
from vllm_omni.diffusion.models.minimax_h3.npu.ulysses_laser import LaserExchange, LaserRequest
from vllm_omni.diffusion.models.taomate_h3.attention import StreamContext, TaoMateH3StreamingAttention, stream_context

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion, pytest.mark.parallel]


def _t2va_inputs(pipeline, **overrides):
    kwargs = _inputs_kwargs()
    kwargs.update(task="t2va", latent_t=5, visual_condition=None, visual_condition_shapes=None, ref_blocks=None)
    return pipeline._build_denoise_inputs(**{**kwargs, **overrides})


def test_laser_request_is_local_to_eligible_t2va_branches():
    pipeline = _step_pipeline(None)
    assert "laser_request" not in _t2va_inputs(pipeline)["branch"].static_kwargs
    pipeline._use_ulysses_laser = True
    assert "laser_request" not in pipeline._build_denoise_inputs(**_inputs_kwargs())["branch"].static_kwargs
    controlled = _t2va_inputs(pipeline, control_rows=torch.zeros(30, 96))
    assert "laser_request" not in controlled["branch"].static_kwargs
    guided = _t2va_inputs(
        pipeline,
        guide_blocks=[{"kind": "image", "frame_index": 1, "latent_h": 4, "latent_w": 6}],
        visual_condition=torch.zeros(6, 96),
        visual_condition_shapes=[(1, 4, 6)],
    )
    assert "laser_request" not in guided["branch"].static_kwargs
    first = _t2va_inputs(pipeline)["branch"]
    second = _t2va_inputs(pipeline)["branch"]
    request = first.static_kwargs["laser_request"]
    assert isinstance(request, LaserRequest)
    assert (request.total, request.valid) == (first.seq_len, first.used_len)
    assert first.used_len < first.seq_len
    assert second.static_kwargs["laser_request"] is not request


@pytest.mark.parametrize("admitted", [True, False])
@torch.inference_mode()
def test_laser_step_reaches_packed_attention_or_uses_native_path(monkeypatch, admitted):
    model = _small_dit(monkeypatch, SDPABackend)
    pipeline = _step_pipeline(model)
    pipeline._use_ulysses_laser = True
    inputs = _t2va_inputs(pipeline)
    branch = inputs["branch"]
    kwargs = branch.forward_kwargs(
        video_rows=inputs["video_rows"],
        audio_rows=inputs["audio_rows"],
        t_video=0.5,
        t_audio=0.25,
        imgvid_cond_timestep=0.0,
        audio_ref_cond_timestep=0.0,
    )
    block = model.blocks[0]
    hidden = torch.zeros(branch.seq_len, model.arch.hidden_size)
    model.rope.inv_freq.zero_()
    monkeypatch.setattr(model, "_embed", lambda **kw: (hidden, torch.zeros(2, model.arch.time_embed_dim)))
    monkeypatch.setattr(block.adaln_proj, "forward", lambda _: (torch.zeros_like(hidden),) * 6)
    monkeypatch.setattr(block.mlp, "forward", torch.clone)
    monkeypatch.setattr(model.final_layer, "forward", lambda x, **kw: (x, x))
    qkv = tuple(torch.full((branch.seq_len, 2, 4), float(i)) for i in range(3))
    monkeypatch.setattr(block.attn, "_project_qkv", lambda *args: (*qkv, None, None))
    projection = Mock(return_value=(hidden, None))
    monkeypatch.setattr(block.attn.out_proj, "forward", projection)
    group = object()
    monkeypatch.setattr(parallel_state, "get_sp_group", lambda: SimpleNamespace(ulysses_group=group))
    exchange = Mock(spec=LaserExchange)
    exchange.run.return_value = torch.ones_like(hidden).view(1, branch.seq_len, 2, 4)
    native = Mock(return_value=torch.zeros_like(exchange.run.return_value))
    monkeypatch.setattr(block.attn.attention, "forward", native)
    step = Mock(return_value=exchange if admitted else None)
    monkeypatch.setattr(branch.static_kwargs["laser_request"], "for_step", step)
    model(**kwargs)
    step.assert_called_once()
    pg, blocks, rows, total, valid, cu = step.call_args.args
    assert pg is group and blocks is model.blocks and rows.shape == hidden.shape
    assert (total, valid) == (branch.seq_len, branch.used_len)
    assert cu.tolist() == [0, valid, total]
    assert (exchange.run.call_count, native.call_count) == (int(admitted), int(not admitted))
    if admitted:
        attention, q, k, v, metadata = exchange.run.call_args.args
        assert attention is block.attn.attention
        for actual, expected in zip((q, k, v), qkv, strict=True):
            torch.testing.assert_close(actual, expected.unsqueeze(0))
        assert metadata.extra["valid_kv_length"] == valid
        assert metadata.extra["laser_input_scale"] == MINIMAX_H3_LASER_INPUT_SCALE
    torch.testing.assert_close(projection.call_args.args[0], torch.full_like(hidden, float(admitted)))
    if admitted:
        kwargs["video_token_layout"] = replace(kwargs["video_token_layout"], pre_rearranged=True)
        model(**kwargs)
        step.assert_called_once()
        exchange.run.assert_called_once()
        native.assert_called_once()


def test_taomate_forwards_laser_only_outside_streaming(monkeypatch):
    attention = object.__new__(TaoMateH3StreamingAttention)
    torch.nn.Module.__init__(attention)
    attention.layer_name = "blocks.0.attn"
    exchange = Mock(spec=LaserExchange)
    hidden = torch.zeros(2, 4)
    kwargs = dict(rope_table=None, cu_seqlens=torch.tensor([0, 2]), max_seqlen=2, laser_exchange=exchange)
    base = Mock(return_value=hidden)
    monkeypatch.setattr(MiniMaxH3Attention, "forward", base)
    with stream_context(Mock(spec=StreamContext)), pytest.raises(ValueError, match="does not support Laser exchange"):
        attention(hidden, **kwargs)
    base.assert_not_called()
    assert attention(hidden, **kwargs) is hidden
    assert base.call_args.kwargs["laser_exchange"] is exchange
