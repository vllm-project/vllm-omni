# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend spatial attention contracts, without model weights."""

from dataclasses import replace
from inspect import signature
from unittest.mock import Mock, patch

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends.abstract import ImageTokenSpan, VideoTokenLayout, VideoTokenSpan
from vllm_omni.diffusion.attention.backends.fastvideo_vsa import FastVideoVSABackend
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.diffusion.models.minimax_h3.attention import image_spatial_bsa as bsa
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3Attention
from vllm_omni.diffusion.models.taomate_h3.attention import TaoMateH3StreamingAttention

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]
_CPU = torch.device("cpu")


def _layout(text: int) -> VideoTokenLayout:
    return VideoTokenLayout(
        used_len=text + 16384, video_spans=(VideoTokenSpan(start=text, latent_grid=(1, 128, 128), role="target"),)
    )


@pytest.mark.cpu
def test_config_and_unsupported_layouts():
    assert bsa.parse_spatial_keep(1) == 1
    for value in (None, True, "0.125", 0, -1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="npu_h3_image_spatial_keep"):
            bsa.parse_spatial_keep(value)

    layout = _layout(27)
    span = layout.video_spans[0]
    prepare = bsa.ImageSpatialBSA.prepare
    assert prepare(layout, 27, 0.125, _CPU) is None
    with patch.object(bsa, "_resolve_op", return_value=Mock()) as lookup:
        for other in (
            replace(layout, image_spans=(ImageTokenSpan(1, (1, 1)),)),
            replace(layout, video_spans=()),
            replace(layout, video_spans=(span, span)),
            replace(layout, video_spans=(replace(span, role="reference"),)),
            replace(layout, video_spans=(replace(span, latent_grid=(1, 64, 256)),)),
            replace(layout, used_len=16384),
            replace(layout, pre_rearranged=True),
            replace(layout, rf_permutation=(1, 0)),
        ):
            assert prepare(other, 27, 0.125, _CPU) is None
        assert prepare(layout, 28, 0.125, _CPU) is None
        assert prepare(layout, 27, 1, _CPU) is None
        lookup.assert_not_called()
        assert prepare(layout, 27, 0.9999, _CPU) is None


@pytest.mark.cpu
@pytest.mark.parametrize("text", [1, 128, 129, 257])
def test_raster_and_operator_contract(text):
    used = 16384 + text
    q = torch.randn(used + 23, 2, 4, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    op = Mock(side_effect=lambda *args, **options: (args[2], None))
    with patch.object(bsa, "_resolve_op", return_value=op):
        plan = bsa.ImageSpatialBSA.prepare(_layout(text), text, 0.125, _CPU)
    assert plan is not None
    out = plan.run(q, k, v, 0.5)
    assert torch.equal(out[:used], v[:used])
    assert not out[used:].count_nonzero()
    assert torch.equal(plan.order[:text], torch.arange(text))
    start = plan.prefix_blocks * 128
    tile = torch.arange(8)[:, None] * 128 + torch.arange(16)
    assert torch.equal(plan.order[start : start + 128], text + tile.flatten())

    (tq, tk, tv, mask, size), options = op.call_args
    for actual, original in ((tq, q), (tk, k), (tv, v)):
        assert torch.equal(actual, original[plan.order])
    assert size == [128, 128]
    assert options == dict(
        q_input_layout="TND",
        kv_input_layout="TND",
        num_key_value_heads=2,
        scale_value=0.5,
        inner_precise=0,
        actual_seq_lengths=[used],
        actual_seq_lengths_kv=[used],
    )
    prefix = plan.prefix_blocks
    assert mask.dtype == torch.int8
    assert mask.shape == (1, 2, prefix + 128, prefix + 128)
    assert mask[:, :, :prefix].all() and mask[:, :, :, :prefix].all()
    assert mask.diagonal(dim1=-2, dim2=-1).all()
    assert (mask[:, :, prefix:].sum(-1) == round((prefix + 128) * 0.125)).all()


@pytest.mark.cpu
def test_short_tail_ranks_by_valid_mean_per_head():
    q = torch.ones(4 * 128 + 1, 2, 1)
    k = torch.zeros_like(q)
    k[2 * 128 : 3 * 128] = 1
    k[-1, 0] = 2
    mask = bsa._block_mask(q, k, 1, 3)
    assert mask[0, :, 1].tolist() == [[1, 1, 0, 0, 1], [1, 1, 1, 0, 0]]


@pytest.mark.cpu
def test_disabled_plan_preserves_taomate_attention_signature():
    x = torch.zeros(2, 4)
    block = Mock()
    block.adaln_proj.return_value = (x,) * 6
    with (
        patch.object(blocks, "rms_norm_indexed_scale_shift", return_value=x),
        patch.object(blocks, "indexed_gate_rms_norm_scale_shift", return_value=(x, x)),
    ):
        blocks.MiniMaxH3DiTBlock.forward(
            block,
            x,
            t_emb=x,
            combined_indices=torch.arange(2),
            rope_table=x,
            cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
            max_seqlen=2,
            packed_total=2,
            defer_gate=True,
        )
    args, options = block.attn.call_args
    assert "image_spatial_bsa" not in options
    signature(TaoMateH3StreamingAttention.forward).bind(block.attn, *args, **options)


@pytest.fixture
def packed_spatial_call():
    """Build a padded BF16 call with a real spatial plan and recording executors."""
    used = 16384 + 33
    total = used + 17
    q = torch.zeros(total, 1, 128, dtype=torch.bfloat16)
    op = Mock(return_value=(q[:used], None))
    layout = _layout(33)
    with patch.object(bsa, "_resolve_op", return_value=op):
        plan = bsa.ImageSpatialBSA.prepare(layout, 33, 0.125, _CPU)
    assert plan is not None

    layer = MiniMaxH3Attention.__new__(MiniMaxH3Attention)
    torch.nn.Module.__init__(layer)
    dense = Mock(return_value=q[None])
    dense.effective_attention.return_value = (None, FlashAttentionBackend, None)
    dense.parallel_strategy.name = "none"
    dense.use_ring = dense._schedule_configured = dense._has_custom_attention = False
    dense.is_paged_kv_active.return_value = False
    dense._effective_kv_cache_dtype.return_value = None
    layer.attention = dense
    layer.to_gate_compress = None
    layer.softmax_scale = 128**-0.5
    params = dict(
        cu_seqlens=torch.tensor([0, used, total], dtype=torch.int32),
        max_seqlen=used,
        packed_total=total,
        video_layout=layout,
        vsa_prefix_segments=(1, 32),
    )
    return layer, q, plan, params


@pytest.mark.cpu
def test_resolved_vsa_keeps_prefix_with_spatial_plan(packed_spatial_call, monkeypatch):
    """A gateless VSA layer needs its prefix even without a FastH3 environment override."""
    layer, q, plan, params = packed_spatial_call
    monkeypatch.setattr(blocks.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.delenv("VLLM_OMNI_FASTH3_ASCEND_EXPERIMENT", raising=False)
    monkeypatch.delenv("VLLM_OMNI_FASTH3_ASCEND_SPARSITY", raising=False)
    layer.attention.attn_backend = FlashAttentionBackend
    layer.attention.effective_attention.return_value = (None, FastVideoVSABackend, None)

    layer._run_packed_attention(q, q, q, **params, image_spatial_bsa=plan)

    plan.op.assert_not_called()
    layer.attention.assert_called_once()
    metadata = layer.attention.call_args.args[3]
    assert metadata.extra["vsa_h3_prefix_segments"] == (1, 32)
    assert metadata.extra["vsa_h3_gateless"] is True


@pytest.mark.cpu
def test_resolved_flash_uses_spatial_bsa_despite_legacy_vsa_mode(packed_spatial_call, monkeypatch):
    """A legacy FastH3 setting must not veto an eligible resolved Flash layer."""
    layer, q, plan, params = packed_spatial_call
    monkeypatch.setattr(blocks.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setenv("VLLM_OMNI_FASTH3_ASCEND_EXPERIMENT", "vsa")
    monkeypatch.delenv("VLLM_OMNI_FASTH3_ASCEND_SPARSITY", raising=False)

    output = layer._run_packed_attention(q, q, q, **params, image_spatial_bsa=plan)

    plan.op.assert_called_once()
    layer.attention.assert_not_called()
    assert output.shape == q.shape


@pytest.mark.cpu
def test_dispatch_keeps_dense_path_for_incompatible_calls(packed_spatial_call):
    """Preserve the original backend for incompatible calls and propagate operator failures."""
    layer, q, plan, params = packed_spatial_call
    dense, op = layer.attention, plan.op
    used, total = params["max_seqlen"], params["packed_total"]
    assert not plan.supports(q[None], q[None], q[None].float(), used, total)
    assert not plan.supports(q[None], q[None], q[None], used, total * 2)
    assert not plan.supports(q[None], q[None], q[None], used - 1, total)
    batch = q.expand(2, -1, -1, -1)
    assert not plan.supports(batch, batch, batch, used, total)
    with patch.object(FlashAttentionBackend, "supports_packed_mask_free", return_value=True):
        layer._run_packed_attention(q, q, q, **params)
        layer._run_packed_attention(q, q, q, **params, image_spatial_bsa=plan, gate_compress=q)
        for flag in ("_schedule_configured", "_has_custom_attention"):
            with patch.object(dense, flag, True):
                layer._run_packed_attention(q, q, q, **params, image_spatial_bsa=plan)
        with patch.object(dense, "_effective_kv_cache_dtype", return_value=torch.int8):
            layer._run_packed_attention(q, q, q, **params, image_spatial_bsa=plan)
        assert dense.call_count == 5
        dense.reset_mock()
        op.assert_not_called()
        layer._run_packed_attention(q, q, q, **params, image_spatial_bsa=plan)
        op.assert_called_once()
        dense.assert_not_called()
        op.return_value = q, None
        with pytest.raises(RuntimeError, match="incompatible output"):
            layer._run_packed_attention(q, q, q, **params, image_spatial_bsa=plan)
        dense.assert_not_called()


@pytest.mark.cpu
@pytest.mark.parametrize("last_steps", [True, "2", 1.5, 0, -1, 7])
def test_reject_invalid_spatial_step_count(tmp_path, mocker, last_steps):
    """Reject counts outside the checkpoint schedule, even when the keep fraction is omitted."""
    import json

    from tests.diffusion.models.minimax_h3.test_minimax_h3_image import _RELEASE_PDD
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as h3i

    release = {"partition": "image", "tasks": ["t2i"], "pdd_fused_heads": "heads"}
    index = {"_class_name": "MiniMaxH3ImagePipeline", "_minimax_h3": release}
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    (tmp_path / "pdd_config.json").write_text(json.dumps(_RELEASE_PDD))
    config = OmniDiffusionConfig(
        model=str(tmp_path), dtype=torch.bfloat16, additional_config={"npu_h3_image_spatial_last_steps": last_steps}
    )
    mocker.patch.object(h3i, "get_local_device", return_value=_CPU)
    mocker.patch.object(h3i.MiniMaxH3ImagePipeline, "_resolve_model_root", return_value=tmp_path)
    with pytest.raises(ValueError, match="npu_h3_image_spatial_last_steps"):
        h3i.MiniMaxH3ImagePipeline(od_config=config)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "rule",
    [
        None,
        [],
        [{"keep": 0.5}],
        [{"steps": [True], "keep": 0.5}],
        [{"steps": "0-6", "keep": 0.5}],
        [{"steps": "0", "layers": [50], "keep": 0.5}],
        [{"steps": "0", "layers": "2-1", "keep": 0.5}],
        [{"steps": "2", "layers": "2-999999999", "keep": 0.5}],
        [{"steps": "0", "layers": [], "keep": 0.5}],
        [{"steps": "0", "keep": 0.0}],
        [{"steps": "0", "keep": 0.5, "unknown": True}],
        [{"steps": "2-4", "keep": 0.5}, {"steps": [3], "layers": [0], "keep": 0.75}],
    ],
)
def test_invalid_spatial_schedule(rule):
    """Reject out-of-range, ambiguous and malformed step/layer rules."""
    with pytest.raises(ValueError):
        bsa.parse_spatial_schedule(rule, 6, 50)


@pytest.mark.cpu
def test_spatial_schedule_layer_budgets():
    """Keep unselected and rounded-full calls dense. Do not mutate the shared plan."""
    rules = [
        {"steps": "1,3", "layers": "0,3-4", "keep": 0.375},
        {"steps": [3], "layers": [1], "keep": 0.5},
        {"steps": [4], "keep": 0.9999},
    ]
    rows = bsa.parse_spatial_schedule(rules, 6, 5)
    with patch.object(bsa, "_resolve_op", return_value=Mock()):
        plan = bsa.ImageSpatialBSA.prepare(_layout(27), 27, 0.375, _CPU)
    assert plan is not None
    assert all(plan.for_step(rows[i]) is None for i in (0, 2, 4, 5))
    first = plan.for_step(rows[1])
    later = plan.for_step(rows[3])
    assert first is not None and later is not None
    assert first.forward_kwargs(1) == {} and later.forward_kwargs(2) == {}
    assert later.forward_kwargs(1)["image_spatial_bsa"].keep_blocks == 64
    for index in (0, 3, 4):
        selected = later.forward_kwargs(index)["image_spatial_bsa"]
        assert selected.keep_blocks == 48 and selected.order is plan.order and selected.inverse is plan.inverse
    assert plan.forward_kwargs(2)["image_spatial_bsa"] is plan
    assert not plan.layer_counts


@pytest.mark.cpu
@pytest.mark.parametrize("text_len", [27, 128, 129])
def test_spatial_neighbors_protect_interior_and_edges(text_len):
    """Protect all eight adjacent tile positions as well as self, without row wrap."""
    with patch.object(bsa, "_resolve_op", return_value=Mock()):
        base = bsa.ImageSpatialBSA.prepare(_layout(text_len), text_len, 0.01, _CPU)
    assert base is not None and base.neighbors is None
    plan = base.with_neighbors()
    p = (text_len + 127) // 128
    assert plan.keep_blocks == p + 9
    assert plan.neighbors is not None
    assert not plan.neighbors[p + 7, p + 8]
    assert plan.neighbors[p + 7, p + 15]
    assert plan.neighbors[-1].nonzero().flatten().tolist() == [p + i for i in (118, 119, 126, 127)]
    step = plan.for_step((0.01, 0.375, 1.0))
    assert step is not None
    assert step.forward_kwargs(0)["image_spatial_bsa"].keep_blocks == p + 9
    assert step.forward_kwargs(1)["image_spatial_bsa"].neighbors is plan.neighbors
    assert step.forward_kwargs(2) == {}
    q = torch.ones((text_len + 16384, 2, 1))
    k = torch.arange(q.size(0), dtype=q.dtype)[:, None, None].expand_as(q)
    actual = bsa._block_mask(q, k, p, plan.keep_blocks, plan.neighbors)
    assert actual[0, :, :p].all() and actual[0, :, :, :p].all()
    center = p + 9
    assert actual[0, 0, center].nonzero().flatten().tolist() == list(range(p)) + [
        p + i for i in (0, 1, 2, 8, 9, 10, 16, 17, 18)
    ]
    assert (actual[0, :, p:].sum(-1) == plan.keep_blocks).all()


@hardware_test(res={"npu": "A3"}, num_cards=1)
@pytest.mark.parametrize(
    "keep,size,extra_args,canvas,last_steps,expected_sparse_steps",
    [
        (0.95, 4096, {}, 4096, None, 6),
        (0.25, 4096, {}, 4096, None, (2, 4)),
        (0.375, 4096, {}, 4096, 1, 1),
        (0.5, 4096, {}, 4096, 2, 2),
        (0.5, 4096, {}, 4096, 6, 6),
        (1.0, 4096, {}, 4096, 2, 0),
        (1.0, 4096, {}, 4096, None, 0),
        (0.95, 2048, {}, 2048, None, 0),
        (0.95, 2048, {"min_generation_area": 16777216}, 4096, None, 6),
    ],
)
def test_a3_image_denoise_routes_spatial_plan(keep, size, extra_args, canvas, last_steps, expected_sparse_steps):
    """Route all six steps by the internal canvas, even for a smaller requested image."""
    pytest.importorskip("torch_npu")
    from tests.diffusion.models.minimax_h3.test_minimax_h3_image import _make_stub_denoise_pipeline
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as h3i
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    device = torch.device("npu", 0)
    velocity = torch.zeros(((canvas // 32) ** 2, 96), device=device)
    dit = Mock(spec=["attention_execution"], return_value=(velocity, None))
    dit.attention_execution.strategy_enabled = False
    pipe = _make_stub_denoise_pipeline(dit)
    pipe.device = device
    pipe.od_config.enforce_eager = True
    pipe._spatial_keep = keep
    pipe._spatial_last_steps = last_steps
    if isinstance(expected_sparse_steps, tuple):
        rules = [{"steps": list(expected_sparse_steps), "layers": "1-48", "keep": keep}]
        pipe._spatial_schedule = bsa.parse_spatial_schedule(rules, 6, 50)
        pipe._spatial_neighbors = True
    pipe.num_steps = 6
    pipe.supported_tasks = {"t2i"}
    pipe.min_generation_area = h3i.MINIMAX_H3_IMAGE_DEFAULT_MIN_GENERATION_AREA
    pipe._encode_text = Mock(return_value=(torch.zeros((27, 5120)), torch.zeros(27, dtype=torch.long)))
    params = OmniDiffusionSamplingParams(
        width=size, height=size, extra_args=extra_args, seed=42, generator_device="cpu", output_type="latent"
    )
    request = OmniDiffusionRequest(prompt="A lake", sampling_params=params, request_id="spatial-canvas")
    latent = pipe.forward(DiffusionRequestBatch(requests=[request])).output
    assert latent.shape[-2:] == (canvas // 16, canvas // 16)
    calls = dit.call_args_list
    assert [call.kwargs["pdd_step"] for call in calls] == list(range(6))
    if isinstance(expected_sparse_steps, tuple):
        for index, call in enumerate(calls):
            step_plan = call.kwargs.get("image_spatial_bsa")
            if index in expected_sparse_steps:
                assert step_plan is not None and step_plan.neighbors is not None
                assert step_plan.forward_kwargs(0) == step_plan.forward_kwargs(49) == {}
                assert step_plan.forward_kwargs(1)["image_spatial_bsa"].keep_blocks == 32
            else:
                assert step_plan is None
        return
    first = 6 - expected_sparse_steps
    assert all("image_spatial_bsa" not in call.kwargs for call in calls[:first])
    if expected_sparse_steps:
        plan = calls[first].kwargs["image_spatial_bsa"]
        assert isinstance(plan, bsa.ImageSpatialBSA)
        assert plan.keep_blocks == round(keep * 129)
        assert all(call.kwargs["image_spatial_bsa"] is plan for call in calls[first:])


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_a3_uniform_scores_against_analytic_mean():
    pytest.importorskip("torch_npu")
    device = torch.device("npu", 0)
    plan = bsa.ImageSpatialBSA.prepare(_layout(128), 128, 0.125, device)
    assert plan is not None
    used = 129 * 128
    q = torch.zeros(used + 16, 1, 128, dtype=torch.bfloat16, device=device)
    v = torch.zeros_like(q)
    v[:128] = 1
    out = plan.run(q, q, v, 128**-0.5)
    expected = torch.zeros_like(q)
    expected[:128] = 1 / 129
    expected[128:used] = 1 / 16
    torch.testing.assert_close(out, expected, rtol=0.01, atol=0)


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_a3_per_head_partial_blocks_against_sdpa():
    """Check both heads in raster order against an independent token mask.

    A 129-token prefix protects two blocks and leaves a single valid row
    in the final block. Four keys per image block leave one free choice
    after the two prefix blocks and the diagonal. Opposite key slopes
    force the heads to choose the highest and lowest remaining block.
    """
    pytest.importorskip("torch_npu")
    device = torch.device("npu", 0)
    layout = _layout(129)
    plan = bsa.ImageSpatialBSA.prepare(layout, 129, 1 / 32, device)
    assert plan is not None
    assert (plan.prefix_blocks, plan.keep_blocks) == (2, 4)

    used = layout.used_len
    order = plan.order.cpu()
    block = torch.empty_like(order)
    block[order] = torch.arange(used) // 128
    q = torch.zeros(used + 15, 2, 128, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    q[::2, :, 0], q[1::2, :, 0] = 4, 12
    k[:used, 0, 0] = block / 64
    k[:used, 1, 0] = -block / 64
    v = torch.randn(q.shape, generator=torch.Generator().manual_seed(42), dtype=q.dtype)
    v[order[-1], :, 0] = 128
    v[used:] = -128
    scale = 128**-0.5
    actual = plan.run(q.to(device), k.to(device), v.to(device), scale).cpu()

    rows = torch.cat((order[::128], order[1::128], order[127::128]))
    query = block[rows, None]
    key = block[None, :]
    high = torch.where(query == 129, 128, 129)
    low = torch.where(query == 2, 3, 2)
    mask = (query < 2) | (key < 2) | (key == query) | (key == torch.stack((high, low)))
    expected = torch.nn.functional.scaled_dot_product_attention(
        q[rows].transpose(0, 1).float(),
        k[:used].transpose(0, 1).float(),
        v[:used].transpose(0, 1).float(),
        attn_mask=mask,
        scale=scale,
    )
    torch.testing.assert_close(actual[rows].float(), expected.transpose(0, 1), rtol=0.02, atol=0.002)
    assert not actual[used:].count_nonzero()
