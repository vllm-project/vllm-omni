# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import ModuleType, SimpleNamespace
from typing import cast

import pytest

from vllm_omni.worker.ngram_adapter import (
    add_ngram_single_token_graphs,
    allow_ascend_scheduler_ngram,
    is_thinker_ngram,
    scheduler_ngram_factory,
    use_duplex_turn_end,
    use_scheduler_ngram,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def thinker_config():
    return SimpleNamespace(
        device_config=SimpleNamespace(device_type="npu"),
        model_config=SimpleNamespace(
            use_v2_model_runner=True,
            model_stage="llm",
            architecture="MiniCPMO45OmniForConditionalGeneration",
        ),
        speculative_config=SimpleNamespace(method="ngram"),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
        kv_transfer_config=None,
    )


def test_ascend_mrv2_thinker_uses_scheduler_drafts(thinker_config):
    fallback = object()
    factory = scheduler_ngram_factory(lambda *_: fallback)
    speculator = factory(thinker_config, object())

    assert speculator is not fallback
    assert speculator.draft_logits is None
    assert speculator.propose(dummy_run=True) is None
    assert speculator.add_request(0, object()) is None
    assert speculator.reset_state() is None
    assert speculator.shutdown() is None

    thinker_config.model_config.model_stage = "talker"
    assert factory(thinker_config, object()) is fallback


def test_ascend_mrv2_thinker_rejects_async_ngram(thinker_config):
    thinker_config.scheduler_config.async_scheduling = True
    with pytest.raises(ValueError, match="async_scheduling: false"):
        use_scheduler_ngram(thinker_config)


def test_ascend_mrv2_thinker_rejects_ngram_gpu(thinker_config):
    thinker_config.speculative_config.method = "ngram_gpu"

    with pytest.raises(ValueError, match="ngram_gpu is unsupported on Ascend MRv2"):
        use_scheduler_ngram(thinker_config)


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
@pytest.mark.parametrize("model_stage", ["llm", "tts"])
def test_ngram_duplex_guard_is_thinker_only_on_both_platforms(thinker_config, device_type, model_stage):
    thinker_config.device_config.device_type = device_type
    thinker_config.model_config.model_stage = model_stage

    assert is_thinker_ngram(thinker_config) is (model_stage == "llm")
    assert use_scheduler_ngram(thinker_config) is (model_stage == "llm" and device_type == "npu")


def _ngram_graph_manager(monkeypatch, thinker_config, missing_size=None):
    import torch
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu import cudagraph_utils

    monkeypatch.setattr(cudagraph_utils, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    monkeypatch.setattr(cudagraph_utils.current_platform, "get_global_graph_pool", lambda: None)
    thinker_config.scheduler_config.max_num_seqs = 8
    thinker_config.parallel_config.tensor_parallel_size = 1
    thinker_config.model_config.max_model_len = 40960
    thinker_config.cache_config = SimpleNamespace(use_kda_recoverssm=False)
    thinker_config.uniform_decode_query_len = 8
    thinker_config.compilation_config = SimpleNamespace(
        prefill_cudagraph_capture_token_sizes=[],
        decode_cudagraph_capture_request_sizes=[n for n in range(1, 9) if n != missing_size],
        max_cudagraph_capture_size=64,
        max_decode_cudagraph_capture_tokens=64,
        use_breakable_cudagraph=False,
    )
    return cudagraph_utils.CudaGraphManager(
        thinker_config, torch.device("cpu"), CUDAGraphMode.FULL_DECODE_ONLY, {1: 1, 8: 8}
    )


def test_ngram_single_token_graphs_preserve_verification(monkeypatch, thinker_config):
    """Exercise native MRv2 request padding and dispatch without capturing on device."""
    from vllm.config import CUDAGraphMode

    manager = _ngram_graph_manager(monkeypatch, thinker_config)
    captures = manager._capture_descs[CUDAGraphMode.FULL]
    original = set(captures)
    assert len(original) == 9
    assert add_ngram_single_token_graphs(manager)
    assert not add_ngram_single_token_graphs(manager)
    assert len(captures) == 12
    assert original.issubset(captures)
    assert [d.num_tokens for d in captures] == sorted((d.num_tokens for d in captures), reverse=True)

    manager._graphs_captured = True
    for rows, padded in enumerate((1, 2, 4, 4, 8, 8, 8, 8), start=1):
        plain = manager.dispatch(rows, rows, 1, 0)
        assert plain in captures
        assert (plain.num_reqs, plain.num_tokens, plain.uniform_token_count) == (padded, padded, 1)
        verify = manager.dispatch(rows, rows * 8, 8, 0)
        assert verify in original
        assert (verify.num_reqs, verify.num_tokens, verify.uniform_token_count) == (rows, rows * 8, 8)
    assert manager.dispatch(8, 8, 1, 0) != manager.dispatch(1, 8, 8, 0)
    assert manager.dispatch(2, 4, None, 0).cg_mode == CUDAGraphMode.NONE
    assert manager.dispatch(9, 9, 1, 0).cg_mode == CUDAGraphMode.NONE


@pytest.mark.parametrize("invalid", ["mode", "captured", "full", "limits", "verify", "wrong-width", "immutable"])
def test_ngram_single_token_graphs_reject_incomplete_plan(monkeypatch, thinker_config, invalid):
    from vllm.config import CUDAGraphMode

    manager = _ngram_graph_manager(monkeypatch, thinker_config)
    if invalid == "mode":
        manager.cudagraph_mode = CUDAGraphMode.FULL
    elif invalid == "captured":
        manager._graphs_captured = True
    elif invalid == "full":
        manager._capture_descs.clear()
    elif invalid == "limits":
        del manager.decode_max_reqs
    elif invalid == "verify":
        manager._capture_descs[CUDAGraphMode.FULL].remove(manager._decode_descs[8, 0, 1][4])
    elif invalid == "wrong-width":
        manager._decode_descs[1, 0, 1][1] = manager._decode_descs[8, 0, 1][1]
    else:
        manager._decode_descs[1, 0, 1] = tuple(manager._decode_descs[1, 0, 1])

    captures = {key: list(table) for key, table in manager._capture_descs.items()}
    tables = {key: table[:] for key, table in manager._decode_descs.items()}
    assert not add_ngram_single_token_graphs(manager)
    assert manager._capture_descs == captures
    assert manager._decode_descs == tables
    assert not hasattr(manager, "decode_max_reqs") or manager.decode_max_reqs == {1: 1, 8: 8}


@pytest.mark.parametrize(
    ("enabled", "backends", "missing_size", "dynamic", "api", "extends"),
    [
        pytest.param(True, ("fa3",), None, False, "legacy", True, id="fa3"),
        pytest.param(True, ("fa3",), None, False, "no-sizes", False, id="no-sizes"),
        pytest.param(True, ("fa3",), None, False, "unknown", False, id="missing-capture-helper"),
        pytest.param(True, ("fa3",), None, False, "per-graph", True, id="per-graph"),
        pytest.param(True, ("fa3",), None, False, "legacy-relay", False, id="legacy-relay"),
        pytest.param(True, ("fa3",), None, False, "no-graphs", False, id="no-graphs"),
        pytest.param(True, ("fa3",), None, False, "no-builder", False, id="no-builder"),
        pytest.param(True, ("fa3",), None, False, "no-capture", False, id="no-capture"),
        pytest.param(True, ("fa3",), None, False, "no-buckets", False, id="no-buckets"),
        pytest.param(True, ("fa3", "fa3"), None, False, "no-tiling", False, id="no-tiling"),
        pytest.param(True, ("fa3",), None, False, "other-manager", False, id="other-manager"),
        pytest.param(True, ("fa3",), None, False, "no-replay", False, id="no-replay"),
        pytest.param(True, ("fa3",), None, False, "no-stream", False, id="no-stream"),
        pytest.param(True, ("fa3",), None, False, "stale-sizes", False, id="stale-sizes"),
        pytest.param(False, ("fa3",), None, False, "per-graph", False, id="disabled"),
        pytest.param(True, ("fia",), None, False, "legacy", False, id="non-fa3"),
        pytest.param(True, ("fa3", "fia"), None, False, "per-graph", False, id="mixed"),
        pytest.param(True, ("fa3",), 4, False, "per-graph", False, id="missing-b4"),
        pytest.param(True, ("fa3",), 8, False, "legacy", False, id="missing-b8"),
        pytest.param(True, ("fa3",), None, True, "per-graph", False, id="dynamic"),
    ],
)
def test_npu_ngram_graphs_at_kv_init(
    monkeypatch, thinker_config, enabled, backends, missing_size, dynamic, api, extends
):
    pytest.importorskip("vllm_ascend")
    from vllm.config import CUDAGraphMode
    from vllm_ascend.worker.v2 import aclgraph_utils

    from vllm_omni.platforms.npu.worker.npu_omni_model_runner import NPUOmniARModelRunner, NPUOmniV2RunnerMixin

    manager = _ngram_graph_manager(monkeypatch, thinker_config, missing_size)
    original = list(manager._capture_descs[CUDAGraphMode.FULL])
    tables = {key: list(table) for key, table in manager._decode_descs.items()}
    limits = manager.decode_max_reqs.copy()

    def collect_sizes(descs):
        return sorted({desc.num_tokens for group in descs.values() for desc in group})

    helper = "collect_sorted_captured_token_sizes"
    if api in ("legacy", "stale-sizes"):
        manager.capture_sizes = collect_sizes(manager._capture_descs)
    if api in ("legacy", "no-sizes"):
        if not hasattr(aclgraph_utils, helper):
            monkeypatch.setattr(aclgraph_utils, helper, collect_sizes, raising=False)
    else:
        monkeypatch.delattr(aclgraph_utils, helper, raising=False)
        if api == "unknown":
            monkeypatch.delattr(aclgraph_utils, "ModelAclGraphManager", raising=False)
        elif api != "other-manager":
            monkeypatch.setattr(aclgraph_utils, "ModelAclGraphManager", type(manager), raising=False)
        if api == "legacy-relay":
            manager._graph_relay = lambda *args: None
        if api == "no-graphs":
            del manager.graphs
        manager.update_stream = None if api == "no-stream" else object()
        if api != "no-replay":
            manager._updatable_graph_replay = lambda *args: None

    names = {
        "fa3": ("vllm_ascend.attention.flash_attention_v3", "AscendFlashAttentionBackend"),
        "fia": ("vllm_ascend.attention.fa_v1", "AscendFlashAttentionBackend"),
    }

    def native_init(self, kv_cache_config):
        self.attn_groups = []
        for i, name in enumerate(backends):
            backend = SimpleNamespace(full_cls_name=lambda key=name: names[key])
            builder = SimpleNamespace(
                build_for_cudagraph_capture=lambda *args: None, capture_sizes=set(), scheduler_buffers={}
            )
            if api == "no-capture":
                del builder.build_for_cudagraph_capture
            if api == "no-buckets":
                del builder.capture_sizes
            if api == "no-tiling" and i == 1:
                del builder.scheduler_buffers
            builders = [] if api == "no-builder" else [builder]
            self.attn_groups.append([SimpleNamespace(backend=backend, metadata_builders=builders)])
        self.cudagraph_manager = manager

    monkeypatch.setattr(NPUOmniV2RunnerMixin, "initialize_kv_cache", native_init)
    runner = object.__new__(NPUOmniARModelRunner)
    monkeypatch.setattr(runner, "_init_omni_prefix_cache", lambda *, is_profiling: None)
    thinker_config.additional_config = {"ngram_single_token_graphs": enabled}
    thinker_config.speculative_config.uses_dynamic_speculative_decoding = lambda: dynamic
    runner.vllm_config = thinker_config
    runner._scheduler_ngram = use_scheduler_ngram(thinker_config)
    runner.num_speculative_steps = 7
    runner.speculative_config = thinker_config.speculative_config
    runner.initialize_kv_cache(None)

    captures = manager._capture_descs[CUDAGraphMode.FULL]
    if api in ("legacy", "stale-sizes"):
        assert manager.capture_sizes == sorted({d.num_tokens for d in captures})
    else:
        assert not hasattr(manager, "capture_sizes")
    if extends:
        assert len(captures) == len(original) + 3
        assert set(original).issubset(captures)
        assert manager._decode_descs[8, 0, 1] == tables[8, 0, 1]
        assert [d.num_reqs for d in manager._decode_descs[1, 0, 1][1:]] == [1, 2, 4, 4, 8, 8, 8, 8]
        assert manager.decode_max_reqs[1] == 8
    else:
        assert captures == original
        assert manager._decode_descs == tables
        assert manager.decode_max_reqs == limits


def test_cuda_ngram_keeps_worker_owned_proposals(thinker_config):
    thinker_config.device_config.device_type = "cuda"
    worker_speculator = object()
    assert scheduler_ngram_factory(lambda *_: worker_speculator)(thinker_config) is worker_speculator


@pytest.mark.parametrize("has_blacklist", [False, True])
def test_ascend_ngram_accepts_versions_with_or_without_v1_fallback(monkeypatch, thinker_config, has_blacklist):
    ascend = ModuleType("vllm_ascend")
    mrv2_utils = ModuleType("vllm_ascend.mrv2_utils")
    monkeypatch.setattr(ascend, "mrv2_utils", mrv2_utils, raising=False)
    monkeypatch.setitem(sys.modules, "vllm_ascend", ascend)
    if has_blacklist:
        monkeypatch.setattr(
            mrv2_utils, "_v2_blacklist", lambda _: ["ngram speculative decoding", "other reason"], raising=False
        )

    allow_ascend_scheduler_ngram()

    if has_blacklist:
        assert mrv2_utils._v2_blacklist(thinker_config) == ["other reason"]
        thinker_config.model_config.model_stage = "tts"
        assert mrv2_utils._v2_blacklist(thinker_config) == ["ngram speculative decoding", "other reason"]
    else:
        assert not hasattr(mrv2_utils, "_v2_blacklist")


@pytest.mark.parametrize("unsupported", [None, "async", "prefix", "batch", "sessions", "method", "device"])
def test_turn_end_experiment_requires_fixed_single_request_cuda(thinker_config, unsupported):
    config = thinker_config
    assert not use_duplex_turn_end(config)
    config.additional_config = {"minicpmo_duplex_turn_end": True}
    config.device_config.device_type = "cuda"
    config.model_config.session_mode = "duplex"
    config.model_config.duplex_max_sessions = 1
    config.model_config.enforce_eager = True
    config.speculative_config.num_speculative_tokens = 1
    config.speculative_config.uses_dynamic_speculative_decoding = lambda: False
    config.scheduler_config.max_num_seqs = 1
    config.parallel_config.world_size = 1
    config.parallel_config.data_parallel_size = 1
    config.cache_config = SimpleNamespace(enable_prefix_caching=False)
    if unsupported is None:
        assert use_duplex_turn_end(config)
        return
    if unsupported == "async":
        config.scheduler_config.async_scheduling = True
    elif unsupported == "prefix":
        config.cache_config.enable_prefix_caching = True
    elif unsupported == "batch":
        config.scheduler_config.max_num_seqs = 2
    elif unsupported == "sessions":
        config.model_config.duplex_max_sessions = 2
    elif unsupported == "method":
        config.speculative_config.method = "dspark"
    else:
        config.device_config.device_type = "npu"
    with pytest.raises(ValueError, match="duplex turn-end proposals require"):
        use_duplex_turn_end(config)


@pytest.mark.parametrize(
    "case",
    [
        "eligible",
        "disabled",
        "chat",
        "mixed",
        "capture",
        "force_listen",
        "interruption",
        "replay",
        "prefill",
        "non_greedy",
        "budget",
        "context",
        "tools",
    ],
)
def test_turn_end_draft_width_is_normalized_before_booking(case):
    from vllm.sampling_params import SamplingParams

    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
    from vllm_omni.engine.duplex.intermediate import build_duplex_append_prompt

    payload: dict[str, object] = {}
    prompt = build_duplex_append_prompt(
        request_id="speech",
        fence=SimpleNamespace(session_id="session", epoch=1, turn_id=1),
        session_config={},
        runtime_config={},
        seq=1,
        turn_seq=1,
        payload=payload,
        final=False,
        prompt_token_ids=[0] * 10,
        model_fields={},
    )
    intermediate_buffer = cast(dict, prompt["model_intermediate_buffer"])
    duplex = intermediate_buffer["duplex"]
    request = SimpleNamespace(
        resumable=True,
        additional_information=prompt.get("additional_information"),
        model_intermediate_buffer=intermediate_buffer,
        sampling_params=SamplingParams(temperature=0),
        is_prefill_chunk=False,
        num_computed_tokens=11,
        num_prompt_tokens=10,
        num_tokens=12,
        num_output_tokens=2,
        max_tokens=10,
    )
    scheduler = object.__new__(OmniARScheduler)
    scheduler._duplex_turn_end = case != "disabled"
    scheduler._scheduler_ngram = None
    scheduler.requests = {"speech": request}
    scheduler.max_model_len = 100
    output = SimpleNamespace(
        num_scheduled_tokens={"speech": 2},
        scheduled_spec_decode_tokens={"speech": [-1]},
        total_num_scheduled_tokens=2,
        num_spec_tokens_to_schedule=1,
    )
    if case == "chat":
        duplex["data_plane"] = False
    elif case == "mixed":
        scheduler.requests["chat"] = request
        output.num_scheduled_tokens["chat"] = 1
        output.total_num_scheduled_tokens += 1
    elif case == "capture":
        duplex["action_capture"] = {"enabled": True}
    elif case == "force_listen":
        payload["force_listen"] = True
    elif case == "interruption":
        payload["duplex_interruption"] = True
    elif case == "tools":
        duplex["session_config"] = {"tools": [{"name": "example"}]}
    elif case == "replay":
        duplex["stage0_window"] = {"replay_cut": "old-request"}
    elif case == "prefill":
        request.num_computed_tokens = 9
        request.is_prefill_chunk = True
    elif case == "non_greedy":
        request.sampling_params = SamplingParams(temperature=0.5)
    elif case == "budget":
        request.max_tokens = 3
    elif case == "context":
        scheduler.max_model_len = 13

    scheduler._limit_thinker_drafts(output)

    kept = case == "eligible"
    assert output.scheduled_spec_decode_tokens == ({"speech": [-1]} if kept else {})
    assert output.num_scheduled_tokens["speech"] == (2 if kept else 1)
    assert output.total_num_scheduled_tokens == sum(output.num_scheduled_tokens.values())
