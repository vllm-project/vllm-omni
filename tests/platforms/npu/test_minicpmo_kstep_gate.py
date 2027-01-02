# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""K-step fallback and decode span checks for the MiniCPM-o Ascend runner."""

import types
from unittest.mock import Mock

import pytest

pytest.importorskip("vllm_ascend")

from vllm.forward_context import BatchDescriptor
from vllm_ascend.compilation.updatable_graph import UpdatableGraph

from tests.helpers.mark import hardware_marks
from vllm_omni.platforms.npu.models import minicpmo_runner, minicpmo_talker_fused_batch, minicpmo_talker_fused_decode
from vllm_omni.platforms.npu.models.minicpmo_runner import MiniCPMONPUARModelRunner
from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.omni, *hardware_marks(res={"npu": "A3"}, num_cards=1)]

KSTEP_SPEC = {"method": "ngram", "num_speculative_tokens": 7}  # K = 8


def _make_runner(spans, infos, has_prefill=False):
    ns = types.SimpleNamespace()
    ns.vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(model_stage="tts", architectures=["MiniCPMO45OmniForConditionalGeneration"]),
        additional_config=None,
        speculative_config=KSTEP_SPEC,
    )
    ns.model_state = types.SimpleNamespace(
        _request_token_spans=lambda input_batch: spans,
    )
    ns.model = types.SimpleNamespace()  # no .talker: codec_model falls back
    # A real MRv2 step's batch carries no vocab_size field (the sampling
    # vocab lives on model_config); the fake mirrors that.
    input_batch = types.SimpleNamespace(has_prefill=has_prefill)
    model_inputs = {"model_intermediate_buffer": infos}
    return ns, input_batch, model_inputs


def _run(ns, input_batch, model_inputs, run_model=None):
    func = MiniCPMONPUARModelRunner._run_kstep_frames
    return func(ns, model_inputs, input_batch, run_model)


@pytest.mark.parametrize("a5", [False, True])
@pytest.mark.parametrize(
    ("rows", "static_graph", "has_triton", "fused_batch_decode", "expected"),
    [
        (4, True, True, None, "per-frame"),
        (4, True, True, False, "per-frame"),
        (2, True, True, True, "fused"),
        (8, True, True, True, "fused"),
        (1, True, True, True, "single"),
        (9, True, True, True, "per-frame"),
        (4, False, True, True, "per-frame"),
        (4, True, False, True, "per-frame"),
    ],
)
def test_full_graph_dispatches_fused_batch_when_enabled(
    monkeypatch, rows, static_graph, has_triton, fused_batch_decode, expected, a5
):
    monkeypatch.setattr(minicpmo_runner, "is_a5", lambda: a5)
    if a5:
        expected = "per-frame"
    descriptor = BatchDescriptor(num_tokens=rows * 16, num_reqs=rows)
    graph = Mock(spec=UpdatableGraph, tasks=[] if static_graph else [object()], provider_sizes={})
    spans = [(i * 16, (i + 1) * 16) for i in range(rows)]
    runner, batch, inputs = _make_runner(spans, [{"req_id": str(i)} for i in range(rows)])
    batch.num_reqs = rows
    if fused_batch_decode is not None:
        runner.vllm_config.additional_config = {"fused_batch_decode": fused_batch_decode}
    runner.vllm_config.speculative_config = {"method": "ngram", "num_speculative_tokens": 15}
    runner._kstep_active = types.MethodType(MiniCPMONPUARModelRunner._kstep_active, runner)
    runner.cudagraph_manager = types.SimpleNamespace(graphs={descriptor: graph})
    runner._run_kstep_frames = Mock(return_value="per-frame")
    single_step = Mock(return_value="single")
    monkeypatch.setattr(minicpmo_talker_fused_decode, "run_fused_step", single_step)
    fused_step = Mock(return_value="fused")
    monkeypatch.setattr(minicpmo_runner, "HAS_TRITON", has_triton)
    monkeypatch.setattr(minicpmo_talker_fused_batch, "run_fused_batch_step", fused_step)

    result = MiniCPMONPUARModelRunner._full_graph_step_output(
        runner, descriptor, model_inputs=inputs, input_batch=batch
    )
    assert result == expected
    assert single_step.call_count == int(expected == "single")
    assert fused_step.call_count == int(expected == "fused")
    assert runner._run_kstep_frames.call_count == int(expected == "per-frame")


@pytest.mark.parametrize("a5", [False, True])
def test_compact_decode_requires_tnd_pse_shift(monkeypatch, a5):
    from vllm_omni.platforms.npu.models import minicpmo_talker_batched_decode
    from vllm_omni.worker import talker_multiframe

    runner, batch, inputs = _make_runner([(0, 16), (16, 32)], [{}, {}])
    prepare = Mock()
    run = Mock()
    monkeypatch.setattr(minicpmo_runner, "is_a5", lambda: a5)
    monkeypatch.setattr(minicpmo_talker_batched_decode, "prepare", prepare)
    monkeypatch.setattr(talker_multiframe, "run", run)

    replay = Mock()
    _run(runner, batch, inputs, run_model=replay)
    assert prepare.call_count == int(not a5)
    assert run.call_args.kwargs["frame_forward"] is (None if a5 else prepare.return_value)
    assert run.call_args.kwargs["run_model"] is replay


@pytest.mark.parametrize("capacity", [None, 256, 512])
def test_static_shape_decode_uses_only_the_selected_bucket(monkeypatch, capacity):
    import torch

    from vllm_omni.platforms.npu.attention import static_shape_backend as backend

    impl = object.__new__(backend.OmniStaticShapeAttentionBackendImpl)
    impl._omni_capacity = 512
    impl._omni_buckets = (512,)
    impl._omni_q_lens = (1,)
    impl._omni_max_rows = 1
    impl.sinks = impl.sliding_window = None
    impl.enable_c8_quant = impl.enable_hamming_sparse = False
    meta = types.SimpleNamespace(
        static_shape_decode_step=True,
        causal=True,
        fia_inputs_persistent=True,
        seq_lens_device=torch.ones(1, dtype=torch.int32),
        actual_seq_lengths_q=[1],
    )
    table = torch.zeros((1, 4), dtype=torch.int32)
    monkeypatch.setattr(backend, "_EXTRA_CTX", types.SimpleNamespace(is_draft_model=False))
    selected = Mock(return_value=capacity)
    monkeypatch.setattr(backend.static_shape_decode, "current_capacity", selected)
    monkeypatch.setattr(impl, "_get_fia_params", Mock(return_value=(None, None, 128, table, None)))
    fallback, fixed = Mock(), Mock()
    monkeypatch.setattr(backend.AscendAttentionBackendImpl, "full_graph_fia", fallback)
    monkeypatch.setattr(impl, "_static_shape_graph_fia", fixed)

    result = impl.full_graph_fia(None, None, None, meta, None)

    selected.assert_called_once_with()
    if capacity == 512:
        assert result is fixed.return_value
        fixed.assert_called_once_with(None, None, None, meta, None, table, 128, 1, capacity)
        fallback.assert_not_called()
    else:
        assert result is fallback.return_value
        fixed.assert_not_called()


def test_static_shape_backend_blocks_talker_fused_frame_without_tnd_pse_shift():
    import torch

    from vllm_omni.platforms.npu.attention.static_shape_backend import OmniStaticShapeAttentionBackendImpl
    from vllm_omni.platforms.npu.models import minicpmo_talker_batched_decode

    impl = object.__new__(OmniStaticShapeAttentionBackendImpl)
    impl._omni_capacity = 4096
    cache_config = Mock(kv_cache_layout="LBNHC")
    impl.vllm_config = Mock(cache_config=cache_config)
    assert impl.supports_tnd_pse_shift is True

    cache_config.kv_cache_layout = "LBHNC"
    assert impl.supports_tnd_pse_shift is False

    cache_config.kv_cache_layout = "LBNHC"
    impl._omni_capacity = 0
    assert impl.supports_tnd_pse_shift is False

    metadata = types.SimpleNamespace(talker_fused_frame=(None, None, 512))
    with pytest.raises(RuntimeError, match=r"TND\+pse_shift"):
        impl.forward_impl(None, None, None, None, metadata, None)

    first = types.SimpleNamespace(
        slot_mapping=torch.zeros(16, dtype=torch.long),
        seq_lens_device=torch.ones(2, dtype=torch.int32),
        block_tables=torch.zeros((2, 4), dtype=torch.int32),
    )
    runner = types.SimpleNamespace(
        vllm_config=types.SimpleNamespace(
            cache_config=types.SimpleNamespace(block_size=128),
            compilation_config=types.SimpleNamespace(
                static_forward_context={"layer": types.SimpleNamespace(impl=impl)}
            ),
        )
    )
    talker = types.SimpleNamespace(_tts_config=types.SimpleNamespace(num_attention_heads=4), _codec_eos_id=1)
    embeds = torch.zeros(32, 8, dtype=torch.bfloat16)
    positions = torch.zeros(32, dtype=torch.long)
    with pytest.raises(ValueError, match="static paged TND"):
        minicpmo_talker_batched_decode.CompactGraph(
            runner, talker, first, {"layer": first}, embeds, positions, 2, 512, 32
        )
    live = types.SimpleNamespace(
        embeds=embeds[:16],
        positions=positions[:16],
        slots=first.slot_mapping[:16],
        lengths=first.seq_lens_device[:1],
        blocks=first.block_tables[:1],
        metadata={"layer": first},
    )
    with pytest.raises(ValueError, match="static FIA"):
        minicpmo_talker_fused_decode.TalkerFusedGraph(runner, talker, live, capacity=512)


def test_decode_width_outside_k_window_declines():
    # Uniform 8x1024 batch (warmup/sizing booked at prompt length): benign.
    spans = [(i * 1024, (i + 1) * 1024) for i in range(8)]
    infos = [{"req_id": str(i)} for i in range(8)]
    ns, input_batch, model_inputs = _make_runner(spans, infos)
    assert _run(ns, input_batch, model_inputs) is None


def test_mixed_spec_warmup_declines_kstep():
    req_ids = ["_warmup_0_", "_warmup_1_"]
    ns, batch, inputs = _make_runner([(0, 8), (8, 9)], [{"req_id": rid} for rid in req_ids])
    batch.req_ids = req_ids
    ns._kstep_ran_last = True
    assert _run(ns, batch, inputs) is None
    assert ns._kstep_ran_last is False


def test_mixed_spec_decode_with_live_request_raises():
    req_ids = ["_warmup_0_", "live"]
    ns, batch, inputs = _make_runner([(0, 8), (8, 9)], [{"req_id": rid} for rid in req_ids])
    batch.req_ids = req_ids
    with pytest.raises(RuntimeError, match="multi-token decode step"):
        _run(ns, batch, inputs)


def test_non_uniform_decode_spans_raise():
    # K-step-armed decode with mixed span widths: a single forward would
    # sample one frame from the last row of each span and corrupt the codec
    # stream and the scheduler accounting; this must fail loudly.
    spans = [(0, 8), (8, 15)]
    infos = [{"req_id": str(i)} for i in range(2)]
    ns, input_batch, model_inputs = _make_runner(spans, infos)
    with pytest.raises(RuntimeError, match="multi-token decode step"):
        _run(ns, input_batch, model_inputs)


def test_span_info_count_mismatch_raises():
    spans = [(0, 8), (8, 16)]
    infos = [{"req_id": "0"}]
    ns, input_batch, model_inputs = _make_runner(spans, infos)
    with pytest.raises(RuntimeError, match="multi-token decode step"):
        _run(ns, input_batch, model_inputs)


def test_gate_passes_to_frame_loop(monkeypatch):
    from vllm_omni.worker import talker_multiframe as multiframe

    seen = {}

    def fake_run(**kwargs):
        seen["frames"] = kwargs["frames"]
        return "frame-loop-output"

    monkeypatch.setattr(multiframe, "run", fake_run)

    spans = [(i * 8, (i + 1) * 8) for i in range(2)]
    infos = [{"req_id": str(i)} for i in range(2)]
    ns, input_batch, model_inputs = _make_runner(spans, infos)
    out = _run(ns, input_batch, model_inputs)
    assert out == "frame-loop-output"
    assert seen["frames"] == 8
    # The per-step arm is on only after a successful frame loop.
    assert ns._kstep_ran_last is True


def test_kstep_forwards_request_sampling_params_from_prefill_through_decode(monkeypatch):
    import random

    import torch

    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import (
        MiniCPMO45OmniTTSForConditionalGeneration,
    )
    from vllm_omni.platforms import current_omni_platform
    from vllm_omni.platforms.npu.models.omni_model_state import NPUOmniModelState
    from vllm_omni.worker import talker_multiframe as multiframe

    seen: dict[str, object] = {}

    def fake_run(**kwargs):
        seen["extra"] = kwargs["model_kwargs_extra"]
        return "frame-loop-output"

    monkeypatch.setattr(multiframe, "run", fake_run)

    params = types.SimpleNamespace(
        temperature=0.65,
        top_k=-1,
        top_p=1.0,
        repetition_penalty=1.05,
        min_tokens=0,
        seed=7,
        stop_token_ids=[1],
    )
    infos = [{"req_id": "r0", "sampling_params": params}, {"req_id": "r1"}]

    model = MiniCPMO45OmniTTSForConditionalGeneration.__new__(MiniCPMO45OmniTTSForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model._k_step_frames = 8
    model._num_audio_tokens = 6562
    model._codec_eos_id = 6561
    model._codec_seed = 42
    model._codec_temperature = 0.8
    model._codec_top_k = 20
    model._codec_top_p = 0.7
    model._codec_repetition_penalty = 1.0
    model._codec_min_tokens = 50
    model._codec_max_tokens = 2048
    model._request_audio_states = {
        "r0": {"step": 0, "codes": torch.tensor([10, 11], dtype=torch.long)},
        "r1": {"step": 0, "codes": torch.tensor([10, 11], dtype=torch.long)},
    }
    model._request_codec_history = {}
    model._request_host_codec_states = {}
    model._host_sample_empty_delta = torch.empty((0, 1), dtype=torch.long)
    model.head_code = torch.nn.ModuleList([torch.nn.Linear(4, 6562)])
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)

    model_state = object.__new__(NPUOmniModelState)
    model_state._npu_kstep_frames = 8
    model_state.model = model
    model_state.intermediate_buffer = types.SimpleNamespace(gather=lambda _ib: infos)
    model_state._request_token_spans = lambda _ib: [(0, 1), (1, 2)]

    NPUOmniModelState.postprocess_model_output(model_state, torch.zeros(2, 4), None, None)

    r0_host_after_prefill = model._request_host_codec_states["r0"]
    assert r0_host_after_prefill["params"] == ((6561,), 6561, (), 0.65, -1, 1.0, 0.0, 1.05, 0.0, 0.0, False)
    expected_r0_rng = random.Random(7)
    expected_r0_rng.random()
    assert r0_host_after_prefill["generator"].getstate() == expected_r0_rng.getstate()

    r1_host_after_prefill = model._request_host_codec_states["r1"]
    assert r1_host_after_prefill["params"] == ((6561,), 6561, (), 0.8, 20, 0.7, 0.0, 1.0, 0.0, 0.0, False)
    expected_r1_rng = random.Random(42)
    expected_r1_rng.random()
    assert r1_host_after_prefill["generator"].getstate() == expected_r1_rng.getstate()

    spans = [(0, 8), (8, 16)]
    ns, input_batch, model_inputs = _make_runner(spans, infos)
    assert _run(ns, input_batch, model_inputs) == "frame-loop-output"

    extra = seen["extra"]
    assert isinstance(extra, dict)
    assert extra["request_sampling_params"] == [params, None]

    model.make_omni_output(
        torch.zeros(2, 4),
        model_intermediate_buffer=extra["model_intermediate_buffer"],
        request_token_spans=[(0, 1), (1, 2)],
        request_sampling_params=extra["request_sampling_params"],
    )
    assert model._request_audio_states["r0"]["min_tokens"] == 0
    assert model._request_host_codec_states["r0"]["params"] == (
        (6561,),
        6561,
        (),
        0.65,
        -1,
        1.0,
        0.0,
        1.05,
        0.0,
        0.0,
        False,
    )
    assert model._request_host_codec_states["r1"]["params"] == (
        (6561,),
        6561,
        (),
        0.8,
        20,
        0.7,
        0.0,
        1.0,
        0.0,
        0.0,
        False,
    )


def test_declined_step_disarms_kstep_state():
    # A width-1 decode step falls back to the plain forward and must not
    # leave per-step K-step state (drafts/postprocess arm) behind.
    spans = [(0, 1), (1, 2), (2, 3)]
    infos = [{"req_id": str(i)} for i in range(3)]
    ns, input_batch, model_inputs = _make_runner(spans, infos)
    ns._kstep_ran_last = True
    assert _run(ns, input_batch, model_inputs) is None
    assert ns._kstep_ran_last is False


def test_prefill_decline_disarms_kstep_state():
    spans = [(0, 14), (14, 25)]
    infos = [{"req_id": str(i)} for i in range(2)]
    ns, input_batch, model_inputs = _make_runner(spans, infos, has_prefill=True)
    ns._kstep_ran_last = True
    assert _run(ns, input_batch, model_inputs) is None
    assert ns._kstep_ran_last is False


def test_propose_draft_tokens_falls_back_after_decline(monkeypatch):
    # After a declined step the runner must defer to the base proposal flow
    # instead of writing speculative CONTINUE rows.
    seen: dict[str, object] = {}
    monkeypatch.setattr(
        OmniARModelRunner,
        "_propose_draft_tokens",
        lambda self, ib, draft, ns_, nr, mm: seen.setdefault("called", (ib, draft)) and None,
    )

    class _FakeRunner(MiniCPMONPUARModelRunner):
        pass

    runner = object.__new__(_FakeRunner)
    runner._kstep_ran_last = False
    draft = types.SimpleNamespace(num_spec_tokens=2)
    out = runner._propose_draft_tokens("ib", draft, 1, 0, None)
    assert seen["called"] == ("ib", draft)
    assert out is None  # the fake base returns None; we propagate it


def test_propose_draft_tokens_writes_continue_after_run():
    # After a successful frame loop the K-step arm reserves K-1 KV rows by
    # writing CONTINUE_TOKEN_ID (0) drafts, as V1 does.
    import numpy as np

    class _FakeRunner(MiniCPMONPUARModelRunner):
        pass

    runner = object.__new__(_FakeRunner)
    runner._kstep_ran_last = True
    runner.req_states = types.SimpleNamespace(draft_tokens=np.full((3, 8), 5, dtype=np.int64))
    ib = types.SimpleNamespace(idx_mapping=np.array([0, 1, 2]))
    written = {}

    class _Handler:
        def set_draft_tokens(self, input_batch, arr):
            written["arr"] = arr

    runner.draft_tokens_handler = _Handler()
    draft = types.SimpleNamespace(num_spec_tokens=2)
    runner._propose_draft_tokens(ib, draft, 1, 0, None)
    assert (written["arr"] == 0).all()
    assert written["arr"].shape == (3, 2)
