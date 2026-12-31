# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prefill and decode graphs must qualify against the reference path."""

import random
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

pytest.importorskip("vllm_ascend")

from vllm.config import CUDAGraphMode

from tests.helpers.mark import hardware_marks
from vllm_omni.platforms.npu.models import (
    minicpmo_talker_batched_decode as talker_batched_decode,
)
from vllm_omni.platforms.npu.models import (
    minicpmo_talker_fused_batch as talker_fused_batch,
)
from vllm_omni.platforms.npu.models import (
    minicpmo_talker_fused_decode as talker_fused_decode,
)
from vllm_omni.platforms.npu.worker import prefill_graph

pytestmark = [pytest.mark.core_model, pytest.mark.omni, *hardware_marks(res={"npu": "A3"}, num_cards=1)]


@torch.inference_mode()
def test_npu_precapture_unmasked_real_free_memory_and_replay(monkeypatch):
    from tests.model_executor.models.minicpmo_4_5.test_encoder_npu_graph import _vision_model
    from vllm_omni.model_executor.models.minicpmo_4_5.encoder_graph import EncoderNPUGraph
    from vllm_omni.platforms import current_omni_platform
    from vllm_omni.platforms.npu.worker.base import OmniNPUWorkerBase

    weight = torch.ones(1, device="npu", dtype=torch.bfloat16)
    graph = EncoderNPUGraph(lambda x, mask: x + 1, max_graphs=2)
    model = _vision_model(graph, weight)
    vision = model.thinker.vpm
    worker = object.__new__(OmniNPUWorkerBase)
    worker.model_runner = SimpleNamespace(model=model)

    worker._capture_auxiliary_graphs()
    assert graph.min_free_bytes == 1 << 30
    assert graph._graph_runners.captures == 2
    for batch in (1, 2):
        x = torch.randn(batch, 1032, 1152, device="npu", dtype=torch.bfloat16)
        torch.testing.assert_close(graph(x, None), x + 1)
    assert graph._graph_runners.captures == 2

    vision._encoder_graph = EncoderNPUGraph(lambda x, mask: x + 1, max_graphs=2, min_free_bytes=1 << 62)
    worker._capture_auxiliary_graphs()
    assert vision._encoder_graph._graph_runners.captures == 0

    vision._encoder_graph = EncoderNPUGraph(lambda x, mask: x + 1, max_graphs=2)
    available = Mock(side_effect=[1 << 30, (1 << 30) - 1])
    monkeypatch.setattr(current_omni_platform, "get_free_memory", available)
    worker._capture_auxiliary_graphs()
    assert vision._encoder_graph._graph_runners.captures == 1
    assert [call.args for call in available.call_args_list] == [(weight.device,)] * 2


def test_prefill_rejects_flash_attention_v3_metadata():
    # FA3 can have the same single-request shape without guaranteeing a fresh KV cache.
    metadata = SimpleNamespace(
        num_actual_tokens=128,
        max_query_len=128,
        causal=True,
        slot_mapping=torch.arange(128),
        scheduler_metadata={},
    )
    assert not prefill_graph._supports_prefill_graph({"layer": metadata}, 128)


def test_thinker_capture_restores_scratch_on_failure(monkeypatch):
    cache = torch.zeros(4, 128, 1, 1)
    impl = Mock(spec=prefill_graph.OmniStaticShapeAttentionBackendImpl, use_bnsd_kv_cache=False)
    impl.key_cache, impl.value_cache = cache, cache.clone()
    runner = Mock(_thinker_prefill_target_attention={"layer"}, _exact_prefill_graphs={128: Mock()})
    runner.vllm_config.compilation_config.static_forward_context = {"layer": Mock(impl=impl)}
    meta = Mock(block_tables=torch.zeros(1, 2, dtype=torch.int32), attn_mask=object())
    monkeypatch.setattr(prefill_graph, "get_forward_context", lambda: Mock(attn_metadata={"layer": meta}))
    monkeypatch.setattr(torch.npu, "mem_get_info", lambda: (8 * 1024**3, 16 * 1024**3))

    def fail(*args):
        cache[1:3].fill_(1)
        raise RuntimeError("reference failed")

    monkeypatch.setattr(prefill_graph, "_capture_shape", fail)
    prefill_graph.capture_thinker_prefills(runner)
    assert runner._exact_prefill_disabled is True
    assert not runner._exact_prefill_graphs
    assert not cache.any()


@pytest.mark.parametrize("stop", ["exception", "hidden", "kv", "skip_k", "skip_v", "memory"])
def test_thinker_second_shape_stop(monkeypatch, stop):
    cache = torch.arange(4 * 128, dtype=torch.float32).view(4, 128, 1, 1)
    impl = Mock(spec=prefill_graph.OmniStaticShapeAttentionBackendImpl, use_bnsd_kv_cache=False)
    impl.key_cache, impl.value_cache = cache.clone(), cache.clone()
    kv = [("layer", c.flatten(0, 1)) for c in (impl.key_cache, impl.value_cache)]
    runner = SimpleNamespace(_thinker_prefill_target_attention={"layer"}, model_config=Mock(get_hidden_size=lambda: 4))
    runner.vllm_config = Mock()
    runner.vllm_config.compilation_config.static_forward_context = {"layer": Mock(impl=impl)}
    meta = SimpleNamespace(block_tables=torch.zeros(1, 2, dtype=torch.int32), attn_mask=object())
    context = SimpleNamespace(attn_metadata={"layer": meta})
    monkeypatch.setattr(prefill_graph, "get_forward_context", lambda: context)
    monkeypatch.setattr(prefill_graph, "override_forward_context", lambda _: nullcontext())
    monkeypatch.setattr(torch.npu, "Stream", Mock())
    free = prefill_graph.PREFILL_CAPTURE_FREE_BYTES
    monkeypatch.setattr(
        torch.npu, "mem_get_info", Mock(side_effect=[(free,), (free,), (free - (stop == "memory"),), (0,)])
    )

    def write_values(rows, fault=None):
        for column, (_, target) in enumerate(kv):
            dst = target[128 : 128 + len(rows), 0, 0]
            values = rows[:, column]
            if fault == ("skip_k", "skip_v")[column]:
                dst[:-1].copy_(values[:-1])
            else:
                dst.copy_(values.roll(1) if fault == "kv" and column == 1 else values)

    def reference(inputs_embeds, **kwargs):
        write_values(inputs_embeds)
        return inputs_embeds

    def capture(runner, model, embeds, *args, **kwargs):
        second = len(embeds) == 129
        write_values(embeds)  # Warmup already populated the rows that replay must overwrite.
        graph = Mock()
        if second and stop == "exception":
            graph.replay.side_effect = RuntimeError("replay failed")
        else:
            graph.replay.side_effect = lambda: write_values(embeds, stop if second else None)
        hidden = embeds + 1 if second and stop == "hidden" else embeds
        return SimpleNamespace(graph=graph, hidden=hidden, kv=kv)

    runner.model = Mock(side_effect=reference)
    monkeypatch.setattr(prefill_graph, "PrefillGraph", capture)
    prefill_graph.capture_thinker_prefills(runner)
    assert runner.model.call_count == (1 if stop in ("exception", "memory") else 2)
    assert torch.equal(impl.key_cache, cache) and torch.equal(impl.value_cache, cache)
    assert getattr(runner, "_exact_prefill_disabled", False) == (stop != "memory")
    expected = {128} if stop == "memory" else set()
    assert runner._exact_prefill_graphs.keys() == runner._exact_prefill_passed == expected


def test_thinker_init_captures_only_fresh_shapes(monkeypatch):
    cache = torch.zeros(4, 128, 1, 1)
    impl = Mock(spec=prefill_graph.OmniStaticShapeAttentionBackendImpl, use_bnsd_kv_cache=False)
    impl.key_cache, impl.value_cache = cache, cache.clone()
    runner = Mock(_thinker_prefill_target_attention={"layer"}, _exact_prefill_graphs={}, _exact_prefill_passed=set())
    runner.vllm_config.compilation_config.static_forward_context = {"layer": Mock(impl=impl)}
    meta = Mock(block_tables=torch.zeros(1, 2, dtype=torch.int32), attn_mask=object())
    monkeypatch.setattr(prefill_graph, "get_forward_context", lambda: Mock(attn_metadata={"layer": meta}))
    monkeypatch.setattr(torch.npu, "mem_get_info", lambda: (8 * 1024**3, 16 * 1024**3))
    captured = []

    def record(runner_arg, context, names, template, table, size):
        captured.append(size)
        runner_arg._exact_prefill_passed.add(size)

    monkeypatch.setattr(prefill_graph, "_capture_shape", record)
    prefill_graph.capture_thinker_prefills(runner)
    assert captured == list(prefill_graph.THINKER_PREFILL_LENGTHS)
    assert not set(captured) & set(range(2, 33))


@pytest.mark.parametrize("mismatch", [None, "hidden", "kv"])
@pytest.mark.parametrize(
    ("thinker", "length", "bucket"),
    [(False, 7, 32), (False, 33, 64), (True, prefill_graph.THINKER_PREFILL_LENGTHS.start, None)],
)
def test_prefill_qualifies_before_replay(monkeypatch, mismatch, thinker, length, bucket):
    output = torch.ones(length, 4, dtype=torch.bfloat16)
    cache = torch.zeros_like(output)
    metadata = Mock(
        spec=["attn_state", "causal", "actual_seq_lengths_q", "num_actual_tokens", "slot_mapping", "attn_mask"],
        attn_state=prefill_graph.AscendAttentionState.PrefillNoCache,
        causal=True,
        actual_seq_lengths_q=[length],
        num_actual_tokens=length,
        slot_mapping=torch.arange(length),
        attn_mask=None,
    )

    def reference(**kwargs):
        assert context.skip_compiled is not thinker
        cache.fill_(2 if mismatch == "kv" else 1)
        return output

    model = Mock(spec=["tts_model", "_flush_deferred_cleanup"], side_effect=reference)
    model.tts_model = model
    runner = Mock(
        spec=[
            "model",
            "lora_config",
            "use_aux_hidden_state_outputs",
            "model_state",
            "vllm_config",
            "_thinker_prefill_target_attention",
        ],
        model=model,
        lora_config=None,
        use_aux_hidden_state_outputs=False,
        model_state=Mock(attn_metadata={"layer": metadata}),
        _thinker_prefill_target_attention={"layer"},
    )
    batch = Mock(
        num_reqs=1,
        has_prefill=True,
        is_dummy=False,
        num_tokens=length,
        num_tokens_after_padding=length,
        req_ids=["ordinary-request"],
    )

    captures = []

    class Graph:
        skip_compiled = False

        def __init__(self, *args, **kwargs):
            bucket = kwargs["bucket"]
            captures.append(bucket)
            self.hidden = torch.ones(bucket or length, 4, dtype=output.dtype) + (
                1 if mismatch == "hidden" or len(captures) > 1 else 0
            )
            self.positions, self.input_ids = args[3:5]
            self.kv = [("layer", cache)]
            self.metadata = {"layer": metadata}
            self.graph = Mock()
            self.graph.replay.side_effect = lambda: cache.fill_(1)
            self.replays = 0

        def bind(self, *args):
            pass

    monkeypatch.setattr(prefill_graph, "PrefillGraph", Graph)
    monkeypatch.setattr(prefill_graph, "_talker_bucket_fits_kv", lambda *_: True)
    context = Mock(slot_mapping={}, attn_metadata={"layer": metadata}, skip_compiled=False)
    monkeypatch.setattr(prefill_graph, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch.npu, "Stream", lambda: None)
    monkeypatch.setattr(torch.npu, "mem_get_info", lambda: (8 * 1024**3, 16 * 1024**3))
    inputs = {"model_intermediate_buffer": [{}], "inputs_embeds": output, "positions": torch.arange(length)}
    if thinker:
        inputs["input_ids"] = torch.arange(length)
    descriptor = Mock(cg_mode=CUDAGraphMode.NONE)
    options = {"thinker": thinker}
    first = prefill_graph.run_prefill(runner, inputs, batch, descriptor, **options)
    assert first is output and model.call_count == 1
    assert captures == [bucket]
    assert context.skip_compiled is False
    second = prefill_graph.run_prefill(runner, inputs, batch, descriptor, **options)
    if mismatch:
        if not thinker:
            assert runner._disabled_prefill_buckets == {bucket}
        else:
            assert runner._exact_prefill_disabled
        assert second is None
        assert not runner._exact_prefill_passed
    else:
        assert runner._exact_prefill_passed == {length}
        assert torch.equal(second, output) and second.data_ptr() != output.data_ptr()
        assert model.call_count == 1
        if not thinker:
            next_length = length + 1
            metadata.actual_seq_lengths_q = [next_length]
            metadata.num_actual_tokens = next_length
            metadata.slot_mapping = torch.arange(next_length)
            batch.num_tokens = next_length
            batch.num_tokens_after_padding = next_length
            output = torch.ones(next_length, 4, dtype=torch.bfloat16)
            cache = torch.zeros_like(output)
            runner._exact_prefill_graphs[bucket].kv = [("layer", cache)]
            inputs.update(inputs_embeds=output, positions=torch.arange(next_length))
            assert prefill_graph.run_prefill(runner, inputs, batch, descriptor, **options) is output
            assert captures == [bucket]
            assert context.skip_compiled is False
            replay = prefill_graph.run_prefill(runner, inputs, batch, descriptor, **options)
            assert torch.equal(replay, output)
            assert replay.data_ptr() != runner._exact_prefill_graphs[bucket].hidden.data_ptr()
            assert model.call_count == 2
        else:
            for name in ("input_ids", "positions"):
                changed = {**inputs, name: inputs[name].int()}
                assert prefill_graph.run_prefill(runner, changed, batch, descriptor, **options) is None
            runner._exact_prefill_graphs = None
            third = prefill_graph.run_prefill(runner, inputs, batch, descriptor, **options)
            assert third is output
            assert captures == [bucket, bucket]
            assert model.call_count == 2
            assert runner._exact_prefill_disabled
            assert not runner._exact_prefill_passed
            assert prefill_graph.run_prefill(runner, inputs, batch, descriptor, **options) is None
            assert model.call_count == 2


@pytest.mark.parametrize(
    ("size", "bucket", "page_size", "sequence_length", "fits"),
    [
        (7, 32, 128, 7, True),
        (33, 64, 32, 33, True),
        (7, 32, 16, 7, False),
        (7, 32, 128, 8, False),
    ],
)
def test_talker_bucket_padding_requires_owned_kv_page(size, bucket, page_size, sequence_length, fits):
    cache = torch.empty(2, page_size, 1, 4)
    impl = Mock(spec=prefill_graph.OmniStaticShapeAttentionBackendImpl, key_cache=cache)
    metadata = {"layer": Mock(seq_lens_list=[sequence_length])}
    layers = {"layer": Mock(impl=impl)}
    assert prefill_graph._talker_bucket_fits_kv(metadata, layers, size, bucket) is fits


def test_thinker_prefill_shapes_share_the_worker_pool(monkeypatch):
    pool = object()
    warmup = Mock()
    runner = Mock(_prefill_graph_warmup_stream=warmup, spec=["_prefill_graph_warmup_stream"])
    pool_handle = Mock(return_value=pool)
    capture = Mock(side_effect=lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(torch.npu, "graph_pool_handle", pool_handle)
    monkeypatch.setattr(torch.npu, "NPUGraph", Mock)
    monkeypatch.setattr(torch.npu, "graph", capture)
    monkeypatch.setattr(torch.npu, "current_stream", Mock)
    monkeypatch.setattr(torch.npu, "stream", lambda _: nullcontext())
    monkeypatch.setattr(prefill_graph, "get_forward_context", lambda: Mock(attn_metadata={}, slot_mapping={}))
    monkeypatch.setattr(prefill_graph, "override_forward_context", lambda _: nullcontext())

    for length in (128, 160):
        positions = torch.arange(length)
        prefill_graph.PrefillGraph(runner, Mock(), torch.zeros(length, 4), positions, positions, {}, {}, thinker=True)

    pool_handle.assert_called_once_with()
    assert [call.kwargs for call in capture.call_args_list] == [{"pool": pool, "stream": warmup}] * 2


@pytest.mark.parametrize("first_finished", [False, True])
def test_kstep_finished_rows_decline_batch_without_writing(first_finished):
    from tests.model_executor.models.minicpmo_4_5.test_talker_kstep_feedback import _make_talker

    model = _make_talker(k_step_frames=2, scripted_samples=[]).to("npu")
    model._request_audio_states = {
        "a": {"finished": first_finished, "_kstep_last_code": torch.tensor([3], device="npu")},
        "b": {"finished": True},
    }
    target = torch.ones(4, 4, device="npu")
    infos = [{"req_id": "a"}, {"req_id": "b"}]
    assert not model.write_kstep_frame_embeddings(target, [(0, 2), (2, 4)], infos, 1)
    torch.testing.assert_close(target, torch.ones_like(target))


@pytest.mark.parametrize(
    ("mode", "route", "capacity"),
    [("turn", None, 128), ("duplex", "alternate", 128), ("turn", "alternate", 256), ("turn", "half", 256)],
)
@pytest.mark.parametrize("matches", [False, True])
def test_fused_decode_checks_shadow_before_commit(monkeypatch, matches, mode, route, capacity):
    graph = Mock(spec=["layer_names", "kv", "bind", "run", "snapshot_kv", "restore_kv", "qualified"])
    graph.layer_names = ("layer",)
    graph.kv = [torch.zeros(2, 1)]
    graph.qualified = None
    graph.snapshot_kv.return_value = (torch.tensor([0]),)
    graph.run.return_value = (torch.ones(1), torch.ones(1))
    runner = Mock(spec=["model_config", "model", "vllm_config", "_run_kstep_frames"])
    runner.vllm_config = Mock(cache_config=Mock(block_size=128))
    runner.model_config = Mock(max_model_len=512)
    runner.model = Mock(spec=[])
    runner._run_kstep_frames.return_value = "reference"
    live = Mock(metadata={"layer": object()}, request_id="request")
    monkeypatch.setattr(talker_fused_decode, "prepare_step", lambda *args: live)
    monkeypatch.setattr(talker_fused_decode, "TalkerFusedGraph", lambda *args, **kwargs: graph)
    monkeypatch.setattr(talker_fused_decode, "summarize", lambda _: ([2], [False], False, 1))
    shadow_check = Mock(return_value=matches)
    monkeypatch.setattr(talker_fused_decode, "check_shadow", shadow_check)
    commit = Mock(return_value="optimized")
    monkeypatch.setattr(talker_fused_decode, "commit", commit)
    runner.model_config.session_mode = mode
    runner.vllm_config.additional_config = {"replica_routing_policy": route}
    batch = Mock(spec=["num_reqs", "seq_lens_np"], num_reqs=1, seq_lens_np=np.array([64]))
    assert talker_fused_decode.run_fused_step(runner, None, {}, batch, None) == "reference"
    assert runner._talker_fused_graphs == {capacity: graph}
    shadow_check.assert_called_once()
    commit.assert_not_called()
    assert talker_fused_decode.run_fused_step(runner, None, {}, batch, None) == (
        "optimized" if matches else "reference"
    )
    assert commit.call_count == int(matches)
    assert graph.run.call_count == (2 if matches else 1)


def test_native_fused_shadow_attempts_are_per_capacity(monkeypatch):
    graphs = {
        cap: Mock(layer_names=("layer",), native_failed=False, native_checks=0, native_attempts=0) for cap in (128, 256)
    }
    graphs[128].native_attempts = 16
    graphs[256].run.side_effect = RuntimeError("capture failed")
    runner = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=512),
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(block_size=128)),
        model=object(),
        _talker_fused_graphs=graphs.copy(),
        _run_kstep_frames=Mock(return_value="reference"),
    )
    live = SimpleNamespace(info={"native_duplex": True}, metadata={"layer": object()})
    monkeypatch.setattr(talker_fused_decode, "prepare_step", lambda *args: live)
    for length in (64, 192):
        batch = SimpleNamespace(seq_lens_np=np.array([length]))
        assert talker_fused_decode.run_fused_step(runner, None, {}, batch, None) == "reference"
    graphs[128].run.assert_not_called()
    graphs[256].run.assert_called_once()
    assert graphs[256].native_attempts == 1


def _make_fused_batch():
    rows, width = 2, talker_fused_batch.WIDTH
    size = rows * width
    slots = torch.arange(size)
    metadata = Mock(seq_lens_device=torch.full((rows,), width), block_tables=torch.zeros(rows, 4), slot_mapping=slots)
    runner = Mock(
        model=Mock(talker=Mock(batch_stop_logits=torch.tensor([0.0, -torch.inf]).expand(size, -1))),
        model_state=Mock(attn_metadata={"layer": metadata}),
        use_aux_hidden_state_outputs=False,
        vllm_config=Mock(
            cache_config=Mock(block_size=128),
            parallel_config=Mock(tensor_parallel_size=1, pipeline_parallel_size=1),
        ),
    )
    runner.model_state._request_token_spans.return_value = [(0, width), (width, size)]
    batch = Mock(num_reqs=rows, has_prefill=False, seq_lens_np=np.full(rows, width))
    inputs = {
        "model_intermediate_buffer": [{} for _ in range(rows)],
        "inputs_embeds": torch.zeros(size, 2, dtype=torch.bfloat16),
        "positions": slots,
    }
    descriptor = Mock(num_reqs=rows, num_tokens=size)
    return runner, descriptor, inputs, batch


def test_fused_batch_noncontiguous_positions_preserve_cached_graph(monkeypatch):
    runner, descriptor, inputs, batch = _make_fused_batch()
    rows = batch.num_reqs
    packed = torch.zeros(talker_fused_batch.WIDTH, rows, 4, dtype=torch.long)
    packed[..., 1].fill_(1)
    graph = Mock(qualified=True, metadata=runner.model_state.attn_metadata, packed=packed)
    runner._talker_fused_batch_graphs = {rows: graph}
    monkeypatch.setattr(talker_fused_batch, "prepare_request", Mock(return_value=object()))
    monkeypatch.setattr(talker_fused_batch, "commit_batch", Mock(return_value="fused"))
    runner._run_kstep_frames.return_value = "baseline"

    inputs["positions"] = torch.arange(descriptor.num_tokens * 2)[::2]
    assert not inputs["positions"].is_contiguous()
    assert talker_fused_batch.run_fused_batch_step(runner, descriptor, inputs, batch, None) == "baseline"
    graph.bind_step.assert_not_called()
    graph.graph.replay.assert_not_called()
    assert runner._talker_fused_batch_graphs[rows] is graph

    inputs["positions"] = inputs["positions"].contiguous()
    assert talker_fused_batch.run_fused_batch_step(runner, descriptor, inputs, batch, None) == "fused"
    graph.graph.replay.assert_called_once_with()
    runner._run_kstep_frames.assert_called_once()


@pytest.mark.parametrize("mismatch", ["", "codec", "stops", "kv", "codec,stops,kv"])
def test_fused_batch_restores_kv_before_qualification(monkeypatch, mismatch):
    runner, descriptor, inputs, batch = _make_fused_batch()
    rows, width = batch.num_reqs, talker_fused_batch.WIDTH
    slots = inputs["positions"]
    cache = slots.clone()
    graph = talker_fused_batch.BatchedTalkerGraph.__new__(talker_fused_batch.BatchedTalkerGraph)
    graph.runner, graph.rows, graph.capacity = runner, rows, talker_fused_batch.CAPACITY
    graph.graph, graph.qualified = None, False
    graph.metadata = runner.model_state.attn_metadata
    graph.step_slots, graph.kv = slots.view(rows, width).t(), [cache]
    graph.packed = torch.zeros(width, rows, 4, dtype=torch.long)
    graph.packed[..., 1].fill_(1)
    runner._talker_fused_batch_graphs = {rows: graph}

    def forward_step():
        cache.add_(1)
        graph.packed[..., 0].copy_(cache.view(rows, width).t())

    def baseline(*args, **kwargs):
        cache.add_(1)
        codes = cache.view(rows, width).clone()
        if "codec" in mismatch:
            codes[0, 0] += 1
        if "kv" in mismatch:
            cache[-1] += 1
        return Mock(
            multimodal_outputs={
                "codes": {"audio": codes.unbind(0)},
                "meta": {"finished": [torch.tensor("stops" in mismatch)] * rows},
            }
        )

    replay = Mock(side_effect=forward_step)
    current = Mock()
    capture_calls = Mock()
    capture_calls.restore_kv.side_effect = graph.restore_kv
    capture_calls.attach_mock(runner._talker_fused_batch_capture_stream.wait_stream, "wait_stream")
    capture_calls.record_graph.return_value = nullcontext()
    monkeypatch.setattr(torch.npu, "NPUGraph", lambda: Mock(replay=replay))
    monkeypatch.setattr(torch.npu, "graph", capture_calls.record_graph)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: current)
    monkeypatch.setattr(torch.npu, "stream", lambda _: nullcontext())
    monkeypatch.setattr(graph, "restore_kv", capture_calls.restore_kv)
    monkeypatch.setattr(graph, "forward_step", forward_step)
    monkeypatch.setattr(graph, "bind_step", Mock())
    monkeypatch.setattr(talker_fused_batch, "prepare_request", Mock(return_value=object()))
    runner._run_kstep_frames.side_effect = baseline

    logger = Mock()
    monkeypatch.setattr(talker_fused_batch, "logger", logger)
    stats = Mock(return_value={"allocated_bytes.all.peak": 100, "reserved_bytes.all.peak": 200})
    monkeypatch.setattr(torch.npu, "memory_stats", stats)
    talker_fused_batch.run_fused_batch_step(runner, descriptor, inputs, batch, None)

    assert [name for name, _, _ in capture_calls.mock_calls[:3]] == ["restore_kv", "wait_stream", "record_graph"]
    capture_calls.wait_stream.assert_called_once_with(current)
    if mismatch:
        assert not graph.qualified
        assert runner._talker_fused_batch_graphs[rows] is None
        talker_fused_batch.run_fused_batch_step(runner, descriptor, inputs, batch, None)
        assert runner._run_kstep_frames.call_count == 2
        logger.warning.assert_called_once()
        message, *args = logger.warning.call_args.args
        assert f"rows={rows} mismatch={mismatch}" in message % tuple(args)
        stats.assert_not_called()
    else:
        assert graph.qualified
        assert torch.equal(cache, slots + 1)
        logger.warning.assert_not_called()
        stats.assert_called_once_with()
        assert logger.info.call_args.args[1:] == ([rows], 100, 200)
    replay.assert_called_once_with()


def test_fused_batch_reports_only_qualified_graphs(monkeypatch):
    graphs: dict[int, Mock | None] = {rows: Mock(qualified=True) for rows in range(2, 9)}
    logger = Mock()
    monkeypatch.setattr(talker_fused_batch, "logger", logger)
    stats = Mock(return_value={"allocated_bytes.all.peak": 100, "reserved_bytes.all.peak": 200})
    monkeypatch.setattr(torch.npu, "memory_stats", stats)
    talker_fused_batch._log_graph_memory(graphs)
    assert logger.info.call_args.args[1:] == (list(range(2, 9)), 100, 200)
    graphs[3] = None
    graphs[5] = Mock(qualified=False)
    talker_fused_batch._log_graph_memory(graphs)
    assert logger.info.call_args.args[1:] == ([2, 4, 6, 7, 8], 100, 200)
    stats.side_effect = RuntimeError("allocator statistics unavailable")
    talker_fused_batch._log_graph_memory(graphs)
    logger.warning_once.assert_called_once()


def test_fused_batch_commits_per_request_eos_and_rng():
    width = talker_fused_decode.WIDTH
    eos = 255
    requests = []
    packed = []
    for row, stop_frame in enumerate((0, 3, width)):
        step = 50 + row
        state = {"step": step, "codes": torch.tensor([row]), "last_code": row, "codec_full_ids": []}
        sampler = {"step": step, "history": [row], "generator": random.Random(row)}
        requests.append(talker_fused_decode.LiveRequest({}, str(row), state, sampler))
        packed.append(
            [
                [10 + row * width + frame if frame < stop_frame else eos, frame < stop_frame, frame >= stop_frame, 0]
                for frame in range(width)
            ]
        )
    hidden = torch.arange(width * len(requests) * 2).reshape(width, len(requests), 2).float()
    talker = Mock()
    talker._request_codec_history = {}
    talker._host_sample_device_ids = torch.arange(eos + 1)
    talker._step_constants.return_value = (
        torch.tensor([0.0, -torch.inf]),
        torch.tensor([-torch.inf, 0.0]),
        torch.tensor(False),
        torch.tensor(True),
        torch.empty((0, 1), dtype=torch.long),
    )
    output = talker_fused_batch.commit_batch(
        talker,
        requests,
        hidden,
        torch.tensor(packed).transpose(0, 1),
        packed,
        [talker_fused_decode.summarize(frames) for frames in packed],
    )

    assert torch.equal(output.text_hidden_states, hidden.transpose(0, 1).reshape(-1, 2))
    stop_ids = talker.set_batch_stop_logits.call_args.args[0].argmax(-1).reshape(len(requests), width).tolist()
    assert stop_ids == [[1] * width, [0] * 3 + [1] * (width - 3), [0] * width]
    out = output.multimodal_outputs
    assert [flag.item() for flag in out["meta"]["finished"]] == [True, True, False]
    for row, (emitted, draws) in enumerate(((0, 1), (3, 4), (width, width))):
        live = requests[row]
        codes = [frame[0] for frame in packed[row][:emitted]]
        rng = random.Random(row)
        for _ in range(draws):
            rng.random()
        assert live.sampler["generator"].getstate() == rng.getstate()
        assert live.state["step"] == live.sampler["step"] == 50 + row + draws
        assert live.state["codec_full_ids"] == [frame[0] for frame in packed[row][:draws]]
        assert live.state["last_code"] == (codes[-1] if codes else row)
        assert live.sampler["history"] == ([row] + codes)[-width:]
        assert live.info["audio_codes"]["current"].item() == packed[row][draws - 1][0]
        assert out["codes"]["audio"][row].reshape(-1).tolist() == codes
        assert out["meta"]["codec_frame_valid"][row].tolist() == [True] * emitted


@pytest.mark.parametrize(("rows", "frame"), [(14, 0), (14, 5), (16, 15)])
def test_compact_projection_uses_wide_frame_positions(rows, frame):
    graph = object.__new__(talker_batched_decode.CompactGraph)
    graph.rows = rows
    graph.projection_lanes = torch.arange(rows) * 16 + frame
    workspace = torch.zeros(rows * 16, 2)

    class Projection(torch.nn.Module):
        def forward(self, values):
            assert values.shape == workspace.shape
            return values * 2, None

    projection = Projection()
    graph.wide_projections = [(projection, workspace)]
    inputs = torch.arange(rows * 2, dtype=workspace.dtype).reshape(rows, 2)

    with graph._original_projection_shapes():
        result, bias = projection(inputs)
        assert torch.equal(result, inputs * 2)
        assert bias is None
    assert torch.equal(workspace[frame::16], inputs)
    assert "forward" not in projection.__dict__


@pytest.mark.parametrize(
    ("rows", "wide_capacity", "replica_route", "session_mode", "mismatch"),
    [
        (2, 512, None, "turn", None),
        (8, 256, None, "turn", None),
        (12, 256, "alternate", "turn", None),
        (9, 256, "alternate", "turn", None),
        (10, 256, "half", "turn", None),
        (15, 256, "alternate", "turn", "kv"),
        (13, 256, "alternate", "turn", None),
        (14, 256, None, "turn", None),
        (14, 256, "half", "duplex", None),
        (14, 256, "alternate", "turn", None),
        (16, None, None, "turn", None),
        (8, 256, None, "turn", "hidden"),
        (16, 256, None, "turn", "kv"),
    ],
)
def test_compact_batch_checks_the_entire_kstep(monkeypatch, rows, wide_capacity, replica_route, session_mode, mismatch):
    monkeypatch.setattr(torch.npu, "Stream", lambda: None)
    monkeypatch.setattr(torch.npu, "graph_pool_handle", lambda: None)
    tokens = rows * 16
    wide = torch.arange(tokens * 2, dtype=torch.bfloat16).reshape(tokens, 2)
    kv = [torch.zeros(rows + 1, 3, dtype=torch.bfloat16) for _ in range(2)]
    metadata = Mock(
        seq_lens_device=torch.full((rows,), 32), block_tables=torch.zeros(rows, 4), slot_mapping=torch.arange(tokens)
    )
    runner = Mock(spec=["model_config", "model_state", "vllm_config"])
    runner.vllm_config = Mock(
        cache_config=Mock(block_size=128),
        additional_config={
            "wide_decode_graph_max_context": wide_capacity,
            "replica_routing_policy": replica_route,
        },
    )
    runner.model_config = Mock(max_model_len=512, session_mode=session_mode)
    runner.model_state = Mock(attn_metadata={"layer": metadata})
    runner.model_state._request_token_spans.return_value = [(i, i + 16) for i in range(0, tokens, 16)]
    batch = Mock(num_reqs=rows, has_prefill=False, seq_lens_np=np.full(rows, 32))
    inputs = {
        "model_intermediate_buffer": [{} for _ in range(rows)],
        "inputs_embeds": wide,
        "positions": torch.arange(tokens),
    }

    if 8 < rows < 16 and (replica_route not in ("alternate", "half") or session_mode != "turn"):
        assert talker_batched_decode.prepare(runner, None, inputs, batch, 16) is None
        return
    if rows > 8 and wide_capacity == 256:
        batch.seq_lens_np.fill(wide_capacity + 1)
        assert talker_batched_decode.prepare(runner, None, inputs, batch, 16) is None
        batch.seq_lens_np.fill(32)

    class Graph:
        def __init__(self, *args, **kwargs):
            self.metadata = {"layer": metadata}
            self.slots = torch.arange(rows)
            self.kv = kv
            if rows > 8:
                assert args[-3:] == (rows, wide_capacity or 512, tokens)

        def prepare_step(self, *args):
            pass

        def bind(self, first, embeds, positions, width, frame, active_rows):
            assert active_rows == rows
            self.frame = frame

        def replay(self):
            result = wide[self.frame : tokens : 16]
            if self.frame == 7 and mismatch == "kv":
                self.kv[-1][rows - 1].fill_(1)
            if self.frame == 7 and mismatch == "hidden":
                result = result + 2
            return result

    monkeypatch.setattr(talker_batched_decode, "CompactGraph", Graph)
    forward = talker_batched_decode.prepare(runner, None, inputs, batch, 16)
    assert forward is not None
    reference = Mock(return_value=wide)
    for frame in range(16):
        assert torch.equal(forward(frame, reference), wide[frame:tokens:16])
    assert reference.call_count == 16
    assert all(not cache.any() for cache in kv)
    if mismatch is None:
        assert len(runner._talker_compact_ready) == 1
        forward = talker_batched_decode.prepare(runner, None, inputs, batch, 16)
        assert torch.equal(forward(0, reference), wide[0:tokens:16])
        assert reference.call_count == 16
    else:
        assert not runner._talker_compact_ready and runner._talker_compact_rejected


@pytest.mark.parametrize(
    ("length", "bucket"),
    [(6, None), (7, 32), (32, 32), (33, 64), (64, 64), (65, None)],
)
def test_talker_prefill_bucket_rounds_live_lengths(length, bucket):
    assert prefill_graph.talker_prefill_bucket(length) == bucket


def test_prefill_reload_keeps_graph_addresses_and_original_forward(monkeypatch):
    from vllm_omni.platforms.npu.worker import thinker_prefill_w8a8 as prefill

    layer = torch.nn.Linear(2, 2)
    layer.mlp = SimpleNamespace(gate_up_proj=layer)
    original = layer.forward
    monkeypatch.setattr(prefill, "pack_gate_up", lambda w: (w.clone(), w.sum(1)))
    assert prefill._pack_or_refresh([layer]) == 1
    packed, scale = layer._minicpmo_w8a8_gate_up, layer._minicpmo_w8a8_weight_scale
    with torch.no_grad():
        layer.weight.fill_(7)
    assert prefill._pack_or_refresh([layer]) == 1
    assert layer._minicpmo_bf16_forward == original
    assert layer._minicpmo_w8a8_gate_up is packed and layer._minicpmo_w8a8_weight_scale is scale
    torch.testing.assert_close(packed, layer.weight)
    torch.testing.assert_close(scale, layer.weight.sum(1))


def test_prefill_failed_repack_does_not_publish_partial_weights(monkeypatch):
    from vllm_omni.platforms.npu.worker import thinker_prefill_w8a8 as prefill

    layers = [torch.nn.Linear(2, 2) for _ in range(2)]
    for layer in layers:
        layer.mlp = SimpleNamespace(gate_up_proj=layer)
    monkeypatch.setattr(prefill, "pack_gate_up", lambda w: (w.clone(), w.sum(1)))
    assert prefill._pack_or_refresh(layers) == 2
    first = layers[0]
    before = first._minicpmo_w8a8_gate_up.clone()

    def pack(weight):
        if weight is layers[1].weight:
            raise RuntimeError("failed to pack second layer")
        return weight + 1, weight.sum(1)

    monkeypatch.setattr(prefill, "pack_gate_up", pack)
    with pytest.raises(RuntimeError, match="second layer"):
        prefill._pack_or_refresh(layers)
    torch.testing.assert_close(first._minicpmo_w8a8_gate_up, before)


@pytest.mark.parametrize("failure", ["setup", "replay", "guard"])
def test_native_fused_decode_fallback(monkeypatch, failure):
    runner = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=512),
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(block_size=128)),
        model=object(),
        _talker_fused_graphs={256: object()},
        _run_kstep_frames=Mock(return_value="reference"),
    )
    live = SimpleNamespace(info={"native_duplex": True}, metadata={"layer": object()}, request_id="req")
    monkeypatch.setattr(talker_fused_decode, "prepare_step", lambda *args: live)
    graph = Mock(layer_names=("layer",), native_failed=False, native_checks=2)
    if failure == "guard":
        graph.run.return_value = (None, None)
        monkeypatch.setattr(talker_fused_decode, "summarize", lambda _: (None, None, True, 0))
    else:
        graph.run.side_effect = RuntimeError("capture failed")
    factory = Mock(return_value=graph, side_effect=ValueError("setup failed") if failure == "setup" else None)
    monkeypatch.setattr(talker_fused_decode, "TalkerFusedGraph", factory)
    batch = SimpleNamespace(seq_lens_np=np.array([64]))
    assert talker_fused_decode.run_fused_step(runner, None, {}, batch, None) == "reference"
    if failure != "guard":
        assert runner._talker_fused_disabled
        assert not runner._talker_fused_graphs
    if failure != "setup":
        graph.restore_kv.assert_called_once_with(graph.snapshot_kv.return_value)
