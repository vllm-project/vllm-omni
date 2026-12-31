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


@pytest.mark.parametrize("mismatch", [False, True])
@torch.inference_mode()
def test_duplex_prefill_qualifies_each_graph_before_reuse(monkeypatch, mismatch):
    from dataclasses import dataclass

    from vllm_ascend.attention import attention_v1

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex import prefill

    @dataclass
    class Attention:
        seq_lens_list: list[int]
        actual_seq_lengths_q: list[int]
        num_actual_tokens: int
        block_tables: torch.Tensor
        slot_mapping: torch.Tensor
        attn_mask: torch.Tensor
        num_prefills = 1
        num_decodes = num_decode_tokens = 0
        causal = True
        pcp_partitioned = False
        diffusion_causal = None
        attn_state = attention_v1.AscendAttentionState.ChunkedPrefill

    class GDN(SimpleNamespace):
        pass

    monkeypatch.setattr(attention_v1, "AscendMetadata", Attention)
    monkeypatch.setattr(prefill, "GDNAttentionMetadata", GDN)
    cache = torch.zeros(1, device="npu")
    graphs = prefill._NPUPrefillGraphs()
    eager_calls = []

    for size in (16, 32):
        embeds = torch.ones(size, 4, device="npu")
        positions = torch.arange(size, device="npu")
        attn = Attention([size], [size], size, positions, positions, torch.ones(1, device="npu"))
        chunk = SimpleNamespace(
            cu_seqlens_host=[0, size], chunk_indices_chunk32_host=None, chunk_indices_chunk64_host=[]
        )
        gdn = GDN(
            num_actual_tokens=size,
            num_prefills=1,
            num_prefill_tokens=size,
            num_decodes=0,
            num_spec_decodes=0,
            checkpoint=None,
            aiter_prefill_metadata=None,
            write_pos_d=None,
            prefill_state_indices=torch.zeros(1, dtype=torch.long, device="npu"),
            non_spec_prefill_metadata=SimpleNamespace(chunk=chunk),
        )
        ctx = SimpleNamespace(
            attn_metadata={"a": attn, "g": gdn},
            slot_mapping={"a": positions},
            dp_metadata=None,
            ubatch_slices=None,
            additional_kwargs={"capturing": False},
            is_padding=None,
        )
        monkeypatch.setattr(prefill, "_snapshot_gdn_states", lambda meta, ve, idx: (idx, [(cache, cache.clone())]))

        def model(*, input_ids, positions, inputs_embeds):
            cache.add_(1)
            if inputs_embeds is embeds:
                eager_calls.append(size)
            elif mismatch and size == 32:
                return inputs_embeds + 4
            return inputs_embeds + 1

        with prefill.override_forward_context(ctx):
            for _ in range(2):
                assert graphs.run(model, embeds, positions) is None
            cache.zero_()
            torch.testing.assert_close(graphs.run(model, embeds, positions), embeds + 1)
            assert cache.item() == 1
            assert eager_calls == ([16] if size == 16 else [16, 32])
            if mismatch and size == 32:
                assert graphs._disabled and not graphs._graphs
                assert graphs.run(model, embeds, positions) is None
            else:
                embeds.add_(2)
                torch.testing.assert_close(graphs.run(model, embeds, positions), embeds + 1)
                assert cache.item() == 2
                assert len(eager_calls) == len(graphs._graphs)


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


@pytest.mark.parametrize("mismatch", [None, "hidden", "kv"])
@pytest.mark.parametrize(
    ("length", "bucket"),
    [(7, 32), (33, 64)],
)
def test_prefill_qualifies_before_replay(monkeypatch, mismatch, length, bucket):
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
        assert context.skip_compiled is True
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
        ],
        model=model,
        lora_config=None,
        use_aux_hidden_state_outputs=False,
        model_state=Mock(attn_metadata={"layer": metadata}),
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
    descriptor = Mock(cg_mode=CUDAGraphMode.NONE)
    first = prefill_graph.run_prefill(runner, inputs, batch, descriptor)
    assert first is output and model.call_count == 1
    assert captures == [bucket]
    assert context.skip_compiled is False
    second = prefill_graph.run_prefill(runner, inputs, batch, descriptor)
    if mismatch:
        assert runner._disabled_prefill_buckets == {bucket}
        assert second is None
        assert not runner._exact_prefill_passed
    else:
        assert runner._exact_prefill_passed == {length}
        assert torch.equal(second, output) and second.data_ptr() != output.data_ptr()
        assert model.call_count == 1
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
        assert prefill_graph.run_prefill(runner, inputs, batch, descriptor) is output
        assert captures == [bucket]
        assert context.skip_compiled is False
        replay = prefill_graph.run_prefill(runner, inputs, batch, descriptor)
        assert torch.equal(replay, output)
        assert replay.data_ptr() != runner._exact_prefill_graphs[bucket].hidden.data_ptr()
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


@pytest.mark.parametrize("first_finished", [False, True])
@pytest.mark.parametrize("a5", [False, True])
def test_kstep_finished_rows_respect_device_path(monkeypatch, first_finished, a5):
    from tests.model_executor.models.minicpmo_4_5.test_talker_kstep_feedback import _make_talker
    from vllm_omni.platforms import npu

    monkeypatch.setattr(npu, "is_a5", lambda device: a5)
    model = _make_talker(k_step_frames=2, scripted_samples=[]).to("npu")
    with torch.no_grad():
        model.emb_code[0].weight[0].fill_(7)
    model._request_audio_states = {
        "a": {"finished": first_finished, "_kstep_last_code": torch.tensor([43], device="npu")},
        "b": {"finished": True},
    }
    target = torch.ones(4, 4, device="npu")
    infos = [{"req_id": "a"}, {"req_id": "b"}]
    assert model.write_kstep_frame_embeddings(target, [(0, 2), (2, 4)], infos, 1) is a5
    expected = torch.ones_like(target)
    if a5:
        expected[1] = 0 if first_finished else 2
        expected[3] = 0
    torch.testing.assert_close(target, expected)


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


def test_prepare_request_allow_full_vocab_gate():
    eos = 1
    full_vocab_params = ((eos,), eos, (), 0.65, -1, 1.0, 0.0, 1.05, 0.0, 0.0, False)
    talker = SimpleNamespace(
        _request_audio_states={"r1": {"step": 2, "host_condition_seq": 3}},
        _request_host_codec_states={
            "r1": {"step": 2, "history": [10, 20], "params": full_vocab_params, "condition_seq": 3}
        },
        _deferred_cleanup_ids=set(),
        _codec_eos_id=eos,
    )
    info = {"req_id": "r1"}
    assert talker_fused_decode.prepare_request(talker, info, 0, allow_full_vocab=False) is None
    live = talker_fused_decode.prepare_request(talker, info, 0, allow_full_vocab=True)
    assert live is not None
    assert live.request_id == "r1"

    # Non-positive repetition_penalty must be rejected so full-vocab log(penalty) never crashes.
    bad_pen_params = ((eos,), eos, (), 0.65, -1, 1.0, 0.0, 0.0, 0.0, 0.0, False)
    talker._request_host_codec_states["r1"]["params"] = bad_pen_params
    assert talker_fused_decode.prepare_request(talker, info, 0, allow_full_vocab=True) is None
    talker._request_host_codec_states["r1"]["params"] = full_vocab_params

    # Native duplex rows require opt-in and matching condition_seq.
    duplex_info = {"req_id": "r1", "native_duplex": True}
    assert (
        talker_fused_decode.prepare_request(talker, duplex_info, 0, allow_full_vocab=True, allow_native_duplex=False)
        is None
    )
    live_duplex = talker_fused_decode.prepare_request(
        talker, duplex_info, 0, allow_full_vocab=True, allow_native_duplex=True
    )
    assert live_duplex is not None and live_duplex.request_id == "r1"

    talker._request_host_codec_states["r1"]["condition_seq"] = 2
    assert (
        talker_fused_decode.prepare_request(talker, duplex_info, 0, allow_full_vocab=True, allow_native_duplex=True)
        is None
    )


def test_commit_batch_rows_one_does_not_alias_persistent_hidden_frames():
    import random

    eos = 1
    width = 4
    params = ((eos,), eos, (), 0.65, -1, 1.0, 0.0, 1.05, 0.0, 0.0, False)
    state = {"step": 0, "finished": False, "codes": torch.empty(0, dtype=torch.long)}
    sampler = {"step": 0, "finished": False, "history": [2], "params": params, "generator": random.Random(0)}
    live = talker_fused_decode.LiveRequest({"req_id": "r0"}, "r0", state, sampler)

    talker = SimpleNamespace(
        _codec_eos_id=eos,
        _num_audio_tokens=16,
        _step_constants=lambda hidden: (
            torch.tensor([[1.0, 0.0]]),
            torch.tensor([[0.0, 1.0]]),
            torch.tensor(False),
            torch.tensor(True),
            None,
        ),
        set_batch_stop_logits=lambda logits: None,
        _live_output_meta=lambda infos: {},
    )
    hidden_frames = torch.arange(width * 3, dtype=torch.float32).view(width, 1, 3)
    packed_device = torch.zeros((width, 1, 4), dtype=torch.long)
    packed_device[:, 0, 0] = torch.tensor([3, 4, 5, 6])
    packed_device[:, 0, 1] = 1
    packed = [[[3, 1, 0, 0], [4, 1, 0, 0], [5, 1, 0, 0], [6, 1, 0, 0]]]
    samples = [talker_fused_decode.summarize(packed[0])]

    out = talker_fused_batch.commit_batch(talker, [live], hidden_frames, packed_device, packed, samples, width=width)
    snapshot = out.text_hidden_states.clone()
    hidden_frames.fill_(-99.0)
    assert torch.equal(out.text_hidden_states, snapshot)


def test_a5_fused_batch_bounds_sampling_variants_and_reuses_hits(monkeypatch):
    monkeypatch.setattr(talker_fused_batch, "is_a5", lambda: True)
    runner, descriptor, inputs, batch = _make_fused_batch()
    runner._talker_fused_a5_disabled = False
    runner._talker_fused_a5_verified = True
    runner._talker_fused_a5_graphs = {}
    runner._run_kstep_frames.return_value = "baseline"
    packed = torch.zeros(talker_fused_batch.WIDTH, batch.num_reqs, 4, dtype=torch.long)
    graph = Mock(metadata=runner.model_state.attn_metadata, packed=packed)
    create_graph = Mock(return_value=graph)
    monkeypatch.setattr(talker_fused_batch, "BatchedTalkerGraph", create_graph)
    monkeypatch.setattr(talker_fused_batch, "commit_batch", Mock(return_value="fused"))
    live = SimpleNamespace(sampler={})
    monkeypatch.setattr(talker_fused_batch, "prepare_request", Mock(return_value=live))

    def run(temperature):
        live.sampler["params"] = (0, 0, 0, temperature, 0, 0, 0, 1.05)
        return talker_fused_batch.run_fused_batch_step(runner, descriptor, inputs, batch, None)

    limit = talker_fused_batch._A5_FUSED_GRAPH_LIMIT
    for i in range(limit):
        assert run(0.5 + i / 100) == "fused"
    assert run(2.0) == "baseline"
    assert run(0.5) == "fused"
    assert len(runner._talker_fused_a5_graphs) == create_graph.call_count == limit
    assert graph.graph.replay.call_count == limit + 1
    runner._run_kstep_frames.assert_called_once()


def test_fused_batch_noncontiguous_positions_preserve_cached_graph(monkeypatch):
    monkeypatch.setattr(talker_fused_batch, "is_a5", lambda: False)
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
    monkeypatch.setattr(talker_fused_batch, "is_a5", lambda: False)
    runner, descriptor, inputs, batch = _make_fused_batch()
    rows, width = batch.num_reqs, talker_fused_batch.WIDTH
    slots = inputs["positions"]
    cache = slots.clone()
    graph = talker_fused_batch.BatchedTalkerGraph.__new__(talker_fused_batch.BatchedTalkerGraph)
    graph.runner, graph.rows, graph.capacity = runner, rows, talker_fused_batch.CAPACITY
    graph.width = width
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
    logger.exception.assert_not_called()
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


@pytest.mark.parametrize("temp", [0.0, 0.65])
def test_fused_batch_commits_per_request_eos_and_rng(temp):
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import (
        MiniCPMO45OmniTTSForConditionalGeneration,
    )

    width = talker_fused_decode.WIDTH
    eos = 255
    requests = []
    packed = []
    for row, stop_frame in enumerate((0, 3, width)):
        step = 50 + row
        state = {"step": step, "codes": torch.tensor([row]), "last_code": row, "codec_full_ids": []}
        params = ((eos,), eos, (), temp, -1, 1.0, 0.0, 1.05, 0.0, 0.0, False)
        sampler = {"step": step, "history": [row], "generator": random.Random(row), "params": params}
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
    talker._live_output_meta = MiniCPMO45OmniTTSForConditionalGeneration._live_output_meta
    requests[0].info["minicpmo_live"] = {"turn_end": True}
    requests[1].info["minicpmo_live"] = {"turn_end": False}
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
    assert [flag.item() for flag in out["meta"]["minicpmo_live"]] == [True, True, False]
    assert [flag.item() for flag in out["meta"]["live_turn_end"]] == [True, False, False]
    for row, (emitted, draws) in enumerate(((0, 1), (3, 4), (width, width))):
        live = requests[row]
        codes = [frame[0] for frame in packed[row][:emitted]]
        rng = random.Random(row)
        for _ in range(draws if temp > 0 else 0):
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
