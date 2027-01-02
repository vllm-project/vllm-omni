# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import gc
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_5_5.causal_graphs import _istft, _prepare_hift
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import encode_uniform_frames
from vllm_omni.model_executor.models.minicpmo_5_5.graphs import UnitGraphs, _Replay

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("fp16", [False, True])
def test_causal_hift_materializes_filters_before_cast(fp16):
    hift = torch.nn.Module()
    hift.stft_window = torch.hann_window(16)
    hift.conv_pre = torch.nn.utils.parametrizations.weight_norm(torch.nn.Conv1d(4, 4, 3))
    hift.conv_post = torch.nn.Conv1d(4, 2, 3)
    hift.ups = torch.nn.ModuleList([torch.nn.ConvTranspose1d(4, 4, 3)])
    hift.source_downs = torch.nn.ModuleList()
    hift.source_resblocks = torch.nn.ModuleList()
    hift.resblocks = torch.nn.ModuleList()
    hift.f0_predictor = torch.nn.utils.parametrizations.weight_norm(torch.nn.Conv1d(4, 1, 3)).double()
    hift.eval()
    with torch.inference_mode():
        original = hift.conv_pre.weight.clone()
        pitch = hift.f0_predictor.weight.clone()
        prepared = _prepare_hift(hift, hift_fp16=fp16)
    assert not torch.nn.utils.parametrize.is_parametrized(prepared.conv_pre, "weight")
    torch.testing.assert_close(prepared.stft_window, hift.stft_window, rtol=0, atol=0)
    dtype = torch.half if fp16 else torch.float32
    assert prepared.ups[0].weight.dtype == prepared.conv_post.bias.dtype == dtype
    torch.testing.assert_close(prepared.conv_pre.weight, original.to(dtype), atol=0, rtol=0)
    torch.testing.assert_close(prepared.f0_predictor.weight, pitch, atol=0, rtol=0)
    torch.testing.assert_close(hift.conv_pre.weight, original, atol=0, rtol=0)


@pytest.mark.parametrize("frames", [13, 121, 6001])
def test_causal_hift_centered_istft_matches_torch(frames):
    magnitude = torch.rand(2, 9, frames) * 110
    phase = torch.rand_like(magnitude)
    window = torch.hann_window(16)
    clipped = magnitude.clamp_max(100)
    spectrum = torch.complex(clipped * phase.cos(), clipped * phase.sin())
    ref = torch.istft(spectrum, 16, 4, window=window)
    torch.testing.assert_close(_istft(magnitude, phase, window, 4), ref)


def test_replay_owns_stream_state_and_refreshes_every_input():
    ids, history = torch.empty(4), torch.empty(4)
    scratch = torch.zeros(8)
    graph = SimpleNamespace(replay=lambda: torch.add(ids, history, out=scratch[::2]))
    replay = _Replay(graph, (ids, history), (scratch[::2],))
    (first,) = replay.run((torch.arange(4), torch.ones(4)))
    (second,) = replay.run((torch.zeros(4), torch.full((4,), 9)))
    torch.testing.assert_close(first, torch.arange(4.0) + 1)
    torch.testing.assert_close(second, torch.full((4,), 9.0))
    assert first.is_contiguous()


def test_vision_graph_skips_different_grids_with_equal_patch_count(mocker):
    frames = [torch.zeros(3, 14, 448)] * 2
    grids = torch.tensor([[4, 8], [8, 4]])
    model = SimpleNamespace(
        config=SimpleNamespace(insert_layer_id=1), vit_merger=SimpleNamespace(window_kernel_size=(2, 2))
    )
    graphs = UnitGraphs("test", 1)
    run = mocker.patch.object(graphs, "run", return_value=tuple(frames))
    assert encode_uniform_frames(model, frames, grids, graphs) is None
    run.assert_not_called()
    assert encode_uniform_frames(model, frames, grids[:1].expand(2, -1), graphs) is not None
    run.assert_called_once()


@pytest.fixture
def prefill_metadata():
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.prefill import (
        FlashAttentionMetadata,
        GDNAttentionMetadata,
    )

    flash = FlashAttentionMetadata(
        num_actual_tokens=48,
        max_query_len=24,
        max_seq_len=1234,
        query_start_loc=torch.tensor([0, 24, 48]),
        seq_lens=torch.tensor([537, 1234]),
        block_table=torch.empty(2, 32),
        slot_mapping=torch.arange(48),
    )
    gdn = GDNAttentionMetadata(
        num_prefills=2,
        num_prefill_tokens=48,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=48,
    )
    return flash, gdn


def test_prefill_eligibility_requires_known_layout_and_stateless_metadata(prefill_metadata):
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.prefill import _eligible_prefill

    flash, gdn = prefill_metadata
    assert _eligible_prefill([flash, gdn], 48)
    assert not _eligible_prefill([replace(flash, max_query_len=25), gdn], 48)
    assert not _eligible_prefill([flash, replace(gdn, num_prefills=1, num_decodes=1)], 48)
    assert not _eligible_prefill([flash, replace(gdn, checkpoint=object())], 48)
    assert not _eligible_prefill([flash, gdn], 49)
    assert not _eligible_prefill([flash], 48)
    mixed = replace(flash, max_query_len=32, query_start_loc=torch.tensor([0, 16, 48]))
    assert _eligible_prefill([mixed, gdn], 48, (16, 32))
    assert not _eligible_prefill([mixed, gdn], 48, ())
    assert not _eligible_prefill([mixed, gdn], 48, (17, 31))
    assert not _eligible_prefill([mixed, gdn], 48, (17, 32))
    assert not _eligible_prefill([replace(mixed, max_query_len=47), gdn], 48, (1, 47))
    assert not _eligible_prefill([flash, replace(gdn, num_decode_tokens=1)], 48)
    assert not _eligible_prefill([flash, replace(gdn, num_spec_decode_tokens=1)], 48)
    if hasattr(flash, "max_dcp_context_kv_len"):
        plain = replace(flash, max_dcp_context_kv_len=0)
        assert _eligible_prefill([plain, gdn], 48)
        assert not _eligible_prefill([replace(plain, dcp_context_kv_lens=torch.zeros_like(flash.seq_lens)), gdn], 48)
        assert not _eligible_prefill([replace(flash, max_dcp_context_kv_len=8), gdn], 48)
    if hasattr(flash, "rswa_prefix_lens"):
        assert not _eligible_prefill([replace(flash, rswa_prefix_lens=torch.zeros(2, dtype=torch.int32)), gdn], 48)
    if hasattr(flash, "rswa_window"):
        assert not _eligible_prefill([replace(flash, rswa_window=64), gdn], 48)


def test_talker_prefill_uses_bounded_flash_layouts_only(prefill_metadata):
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.prefill import _eligible_prefill

    flash, gdn = prefill_metadata
    assert _eligible_prefill([flash], 48, (24, 24), talker=True)
    assert not _eligible_prefill([flash, gdn], 48, (24, 24), talker=True)
    assert not _eligible_prefill([replace(flash, causal=False)], 48, (24, 24), talker=True)
    mixed = replace(flash, num_actual_tokens=5, max_query_len=4, query_start_loc=torch.tensor([0, 1, 5]))
    assert _eligible_prefill([mixed], 5, (1, 4), talker=True)
    assert not _eligible_prefill([mixed], 5, (2, 3), talker=True)
    assert not _eligible_prefill([mixed], 5, (2, 4), talker=True)


@pytest.mark.parametrize(("rows", "width", "allowed"), [(1, 64, True), (1, 65, False), (8, 3, True), (9, 3, False)])
def test_talker_prefill_replay_bounds(prefill_metadata, rows, width, allowed):
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.prefill import _eligible_prefill

    flash, _ = prefill_metadata
    tokens = rows * width
    group = replace(
        flash,
        num_actual_tokens=tokens,
        max_query_len=width,
        query_start_loc=torch.arange(rows + 1) * width,
        seq_lens=flash.seq_lens[:1].expand(rows),
        block_table=flash.block_table[:1].expand(rows, -1),
        slot_mapping=torch.arange(tokens),
    )
    assert _eligible_prefill([group], tokens, (width,) * rows, talker=True) is allowed


def test_talker_prefill_refreshes_inputs_and_keys_on_kv_storage(prefill_metadata, monkeypatch, mocker):
    from vllm.forward_context import ForwardContext, get_forward_context, override_forward_context

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.prefill import PrefillGraphs

    flash, _ = prefill_metadata
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    graphs = PrefillGraphs(4096, talker=True)
    run = mocker.patch.object(graphs.graphs, "run", return_value=(torch.empty(48, 4),))
    layer = SimpleNamespace(kv_cache=None)

    def model(*, input_ids, positions, intermediate_tensors, inputs_embeds):
        assert intermediate_tensors is None
        ctx = get_forward_context()
        metadata = ctx.attn_metadata["tts"]
        assert ctx.slot_mapping["tts"] is metadata.slot_mapping
        assert metadata.scheduler_metadata is None
        assert metadata.seq_lens.tolist() == [547, 1244]
        assert metadata.block_table.eq(10).all()
        assert metadata.slot_mapping.tolist() == list(range(10, 58))
        return positions[:, None] + inputs_embeds

    def invoke(offset):
        meta = replace(
            flash,
            seq_lens=flash.seq_lens + offset,
            block_table=torch.full_like(flash.block_table, offset),
            slot_mapping=flash.slot_mapping + offset,
        )
        ctx = ForwardContext(
            no_compile_layers={"tts": layer}, attn_metadata={"tts": meta}, slot_mapping={"tts": meta.slot_mapping}
        )
        with override_forward_context(ctx):
            return graphs.run(model, torch.full((48, 4), offset), torch.arange(48) + offset, [24, 24])

    assert invoke(0) is None
    run.assert_not_called()
    layer.kv_cache = torch.zeros(4, 1, 16, 8)
    invoke(0)
    invoke(10)
    layer.kv_cache = layer.kv_cache.clone()
    invoke(10)
    first, updated, rebound = run.call_args_list
    assert first.args[0] == updated.args[0]
    assert first.args[0] != rebound.args[0]
    (out,) = first.args[1](*updated.args[2:])
    torch.testing.assert_close(out, (torch.arange(48)[:, None] + 20).expand(48, 4))


def test_prefill_key_distinguishes_aliased_padding(prefill_metadata, monkeypatch, mocker):
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex import prefill

    flash, gdn = prefill_metadata
    mask = torch.zeros(2, dtype=torch.bool)
    ctx = SimpleNamespace(
        attn_metadata={"flash": flash, "gdn": replace(gdn, has_initial_state=mask)},
        slot_mapping={"flash": flash.slot_mapping},
        dp_metadata=None,
        ubatch_slices=None,
        is_padding=None,
    )
    monkeypatch.setattr(prefill, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    graphs = prefill.PrefillGraphs(4096)
    embeds, positions = torch.zeros(48, 4), torch.arange(48)
    run = mocker.patch.object(graphs.graphs, "run", return_value=(embeds,))
    graphs.run(None, embeds, positions)
    graphs.run(None, embeds, positions, [24, 24])
    ctx.is_padding = mask
    graphs.run(None, embeds, positions)
    first, explicit, masked = run.call_args_list
    assert first.args[0] == explicit.args[0]
    assert len(first.args) == len(masked.args)
    assert first.args[0] != masked.args[0]


@pytest.mark.parametrize("fail_capture", [False, True])
def test_unit_graph_fences_capture_and_restores_gc(monkeypatch, mocker, fail_capture):
    order: list[tuple[object, ...]] = []
    caller, side, graph = mocker.Mock(), mocker.Mock(), mocker.Mock()
    caller.wait_stream.side_effect = lambda stream: order.append(("join", stream))
    side.wait_stream.side_effect = lambda stream: order.append(("wait", stream))
    graph.capture_begin.side_effect = lambda **kwargs: order.append(("begin", gc.isenabled(), kwargs.get("pool")))

    def end():
        order.append(("end", gc.isenabled()))
        if fail_capture:
            raise RuntimeError("capture failed")

    graph.capture_end.side_effect = end
    graph.replay.side_effect = lambda: order.append(("replay", gc.isenabled()))
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: caller)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: side)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: "pool0")
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    graphs = UnitGraphs("test", 1)

    def forward(x):
        order.append(("forward", gc.isenabled()))
        return (x,)

    enabled = gc.isenabled()
    try:
        gc.enable()
        x = torch.ones(1)
        for _ in range(3):
            graphs.run("unit", forward, x)
        assert gc.isenabled()
    finally:
        (gc.enable if enabled else gc.disable)()
    assert order == [
        ("forward", True),
        ("wait", caller),
        ("forward", True),
        ("join", side),
        ("wait", caller),
        ("begin", False, "pool0"),
        ("forward", False),
        ("end", False),
        ("join", side),
        ("forward" if fail_capture else "replay", True),
    ]
    assert graph.reset.call_count == (1 if fail_capture else 0)


def test_unit_graph_shares_pool_preserves_inner_error_and_checks_all_cuda_args(monkeypatch, mocker):
    caller, side = mocker.Mock(), mocker.Mock()
    pool_handle = mocker.Mock(return_value="pool0")
    graphs_created = []

    def make_graph():
        g = mocker.Mock()
        g.capture_end.side_effect = lambda: (_ for _ in ()).throw(RuntimeError("previous error during capture"))
        graphs_created.append(g)
        return g

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: caller)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: side)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", pool_handle)

    class FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def cuda_one():
        return torch.ones(1).as_subclass(FakeCudaTensor)

    unit = UnitGraphs("test", 4)
    assert unit.run("cpu", lambda a, b: (a,), cuda_one(), torch.ones(1))[0].item() == 1.0
    assert not unit._seen

    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: mocker.Mock())
    for key in ("k1", "k2"):
        for _ in range(3):
            unit.run(key, lambda x: (x,), cuda_one())
    pool_handle.assert_called_once_with()
    assert len(unit._graphs) == 2

    monkeypatch.setattr(torch.cuda, "CUDAGraph", make_graph)
    for _ in range(2):
        unit.run("err", lambda x: (x,), cuda_one())
    with pytest.raises(ValueError, match="inner failure"):
        unit.run("err", lambda x: (_ for _ in ()).throw(ValueError("inner failure")), cuda_one())
    assert not unit._capture_disabled
    assert graphs_created[-1].reset.call_count == 1

    for _ in range(2):
        unit.run("oom", lambda x: (x,), cuda_one())
    with pytest.raises(torch.OutOfMemoryError, match="capture OOM"):
        unit.run("oom", lambda x: (_ for _ in ()).throw(torch.OutOfMemoryError("capture OOM")), cuda_one())
    assert not unit._capture_disabled
    assert graphs_created[-1].reset.call_count == 1


def test_flow_graph_limit_and_non_tensor_cache_fallback(monkeypatch, mocker):
    from vllm_omni.model_executor.models.minicpmo_5_5.causal_graphs import _Flow

    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    token = spk = torch.zeros(1)
    cache = {"a": torch.zeros(1)}
    flow = mocker.Mock()
    wrapped = _Flow(flow)
    assert wrapped.graphs.limit >= 192
    run = mocker.patch.object(wrapped.graphs, "run", return_value=(token, cache["a"]))
    wrapped.inference_chunk(token, spk, cache, False, 10)
    run.assert_called_once()
    flow.inference_chunk.assert_not_called()

    mixed = {**cache, "step": 3}
    wrapped.inference_chunk(token, spk, mixed, False, 10)
    flow.inference_chunk.assert_called_once_with(token=token, spk=spk, cache=mixed, last_chunk=False, n_timesteps=10)
    run.assert_called_once()


def test_flow_graph_round_trips_cache_by_name(monkeypatch, mocker):
    from vllm_omni.model_executor.models.minicpmo_5_5.causal_graphs import _Flow

    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    token, speaker = torch.tensor([1]), torch.tensor([2])
    cache = {"z": token, "a": speaker}
    flow = mocker.Mock()
    flow.inference_chunk.return_value = (token, {"a": token, "z": speaker})
    wrapped = _Flow(flow)
    run = mocker.patch.object(wrapped.graphs, "run", side_effect=lambda key, forward, *args: forward(*args))
    mel, updated = wrapped.inference_chunk(token, speaker, cache, True, 4)
    assert run.call_args.args[0] == (("z", "a"), True, 4)
    flow.inference_chunk.assert_called_once_with(token=token, spk=speaker, cache=cache, last_chunk=True, n_timesteps=4)
    assert mel is token and updated["z"] is speaker and updated["a"] is token


def test_vision_graph_guards_grid_divisibility_and_casts_dtype():
    frames = [torch.zeros(3, 14, 14 * 6 * 8, dtype=torch.float32)]
    model = SimpleNamespace(
        config=SimpleNamespace(insert_layer_id=0),
        vit_merger=SimpleNamespace(window_kernel_size=(2, 2)),
    )
    assert encode_uniform_frames(model, frames, torch.tensor([[6, 8]]), UnitGraphs("test", 1)) is None

    frames4 = [torch.zeros(3, 14, 14 * 4 * 4, dtype=torch.float32)]
    bad_kernel = SimpleNamespace(
        config=SimpleNamespace(insert_layer_id=0),
        vit_merger=SimpleNamespace(window_kernel_size=(4, 4)),
    )
    assert encode_uniform_frames(bad_kernel, frames4, torch.tensor([[4, 4]]), UnitGraphs("test", 1)) is None

    seen_dtypes = []

    class Embeddings:
        patch_embedding = SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16))

        def __call__(self, batch, *, patch_attention_mask, tgt_sizes):
            seen_dtypes.append(batch.dtype)
            return torch.zeros((len(batch), 16, 4), dtype=batch.dtype)

    full_model = SimpleNamespace(
        config=SimpleNamespace(insert_layer_id=0),
        vpm=SimpleNamespace(
            embeddings=Embeddings(),
            encoder=SimpleNamespace(layers=[object(), object()]),
            post_layernorm=lambda x: x,
        ),
        vit_merger=SimpleNamespace(
            window_kernel_size=(2, 2),
            layer_norm1=lambda x: x,
            _apply_window_attention=lambda x, h, w: x,
            _apply_mlp_downsample=lambda x, h, w: x,
        ),
        _run_vpm_layers=lambda layers, x, mask, varlen: x,
        merger=lambda x, sizes: [x[0]],
    )
    out = encode_uniform_frames(full_model, frames4, torch.tensor([[4, 4]]), UnitGraphs("test", 1))
    assert out is not None and seen_dtypes == [torch.bfloat16]
