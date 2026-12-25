# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("vllm_ascend")

from vllm_omni.model_executor.models.minicpmo_4_5.config import MINICPMO_NATIVE_ROPE_CONTEXT
from vllm_omni.platforms.npu.models import minicpmo_runner
from vllm_omni.platforms.npu.models.minicpmo_runner import MiniCPMONPUARModelRunner, _minicpmo_mixed_long_prefill
from vllm_omni.platforms.npu.worker import prefill_graph
from vllm_omni.platforms.npu.worker.npu_omni_model_runner import NPUOmniARModelRunner
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("lengths", "prefilling", "is_dummy", "stage", "expected"),
    [
        ([39958], [True], False, "llm", False),
        ([39958, 39925], [True, True], False, "llm", False),
        ([39958, 39925], [True, False], False, "llm", True),
        ([8192, 39925], [True, False], False, "llm", False),
        ([39958, 39925], [True, False], True, "llm", False),
        ([39958, 39925], [True, False], False, "tts", False),
    ],
)
def test_only_active_long_prefill_with_a_decode_peer_uses_eager(lengths, prefilling, is_dummy, stage, expected):
    config = SimpleNamespace(
        model_config=SimpleNamespace(model_stage=stage, architectures=["MiniCPMO45OmniForConditionalGeneration"]),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
    )
    batch = SimpleNamespace(
        has_prefill=any(prefilling),
        is_dummy=is_dummy,
        is_prefilling_np=np.array(prefilling),
        prefill_len_np=np.array(lengths),
    )
    assert _minicpmo_mixed_long_prefill(config, batch) is expected


@pytest.mark.parametrize(
    ("enforce_eager", "native_duplex", "graph_hit", "expected"),
    [
        (False, False, False, "eager"),
        (False, False, True, "graph"),
        (False, True, False, None),
        (True, False, False, "eager"),
    ],
)
def test_kstep_talker_prefill_skips_compile_for_graph_reference_and_fallback(
    monkeypatch, enforce_eager, native_duplex, graph_hit, expected
):
    runner = object.__new__(MiniCPMONPUARModelRunner)
    runner.model_config = SimpleNamespace(
        model_stage="tts", architectures=["MiniCPMO45OmniForConditionalGeneration"], enforce_eager=enforce_eager
    )
    runner.vllm_config = SimpleNamespace(model_config=runner.model_config)
    runner._kstep_ran_last = True
    context = SimpleNamespace(skip_compiled=False)
    monkeypatch.setattr(minicpmo_runner, "get_forward_context", lambda: context)

    def replay(*args):
        assert context.skip_compiled is (not native_duplex)
        return "graph" if graph_hit else None

    def eager(*args, **kwargs):
        assert context.skip_compiled and not native_duplex
        assert not graph_hit
        return "eager"

    replay_graph = Mock(side_effect=replay)
    monkeypatch.setattr(prefill_graph, "run_prefill", replay_graph)
    monkeypatch.setattr(OmniGPUModelRunner, "_call_model", eager)
    batch = SimpleNamespace(is_dummy=False, num_reqs=1, num_tokens=12)
    inputs: dict[str, list[dict[str, object]]] = {"model_intermediate_buffer": [{"native_duplex": native_duplex}]}
    assert runner._call_talker_prefill(inputs, batch, None) == expected
    assert replay_graph.called is (not native_duplex and not enforce_eager)
    assert runner._kstep_ran_last is (expected is None)
    assert not context.skip_compiled


def test_talker_static_kernel_blacklist_is_idempotent(monkeypatch):
    from vllm_ascend.compilation import compiler_interface

    setter = Mock()
    # Newer vllm_ascend revisions drop the hook, so inject it when absent.
    monkeypatch.setattr(compiler_interface, "_set_static_kernel_blacklist", setter, raising=False)
    minicpmo_runner._install_talker_static_kernel_blacklist()
    wrapped = compiler_interface._set_static_kernel_blacklist
    minicpmo_runner._install_talker_static_kernel_blacklist()
    assert compiler_interface._set_static_kernel_blacklist is wrapped
    wrapped(["existing"])
    setter.assert_called_once_with(["existing", "ScatterPaKvCache"])
    setter.reset_mock()
    wrapped(["ScatterPaKvCache"])
    setter.assert_called_once_with(["ScatterPaKvCache"])


def test_talker_static_kernel_blacklist_extends_runtime_tuple(monkeypatch):
    """Current vllm_ascend expands STATIC_KERNEL_BLACKLIST instead of taking a setter."""
    from vllm_ascend.compilation import compiler_interface

    static_kernel = SimpleNamespace(STATIC_KERNEL_BLACKLIST=("StockKernel",))
    monkeypatch.setitem(sys.modules, "vllm_ascend.compilation.static_kernel", static_kernel)
    monkeypatch.delattr(compiler_interface, "_set_static_kernel_blacklist", raising=False)

    minicpmo_runner._install_talker_static_kernel_blacklist()
    minicpmo_runner._install_talker_static_kernel_blacklist()

    assert static_kernel.STATIC_KERNEL_BLACKLIST == ("StockKernel", "ScatterPaKvCache")
    assert list(static_kernel.STATIC_KERNEL_BLACKLIST).count("ScatterPaKvCache") == 1
    assert not hasattr(compiler_interface, "_set_static_kernel_blacklist")


def test_talker_static_kernel_blacklist_reaches_runtime(monkeypatch):
    static_kernel = pytest.importorskip("vllm_ascend.compilation.static_kernel")
    from npugraph_ex._acl_concrete_graph import static_kernel as runtime
    from vllm_ascend.compilation import compiler_interface

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.delattr(compiler_interface, "_set_static_kernel_blacklist", raising=False)
    monkeypatch.setattr(static_kernel, "STATIC_KERNEL_BLACKLIST", ("StockKernel",))
    setter = Mock()
    monkeypatch.setattr(runtime, "_set_static_kernel_blacklist", setter)

    minicpmo_runner._install_talker_static_kernel_blacklist()
    minicpmo_runner._install_talker_static_kernel_blacklist()
    static_kernel.initialize_static_kernel_runtime(Mock())

    setter.assert_called_once_with(["StockKernel", "ScatterPaKvCache"])


def test_talker_static_kernel_blacklist_is_noop_without_supported_contract(monkeypatch):
    from vllm_ascend.compilation import compiler_interface

    module_name = "vllm_ascend.compilation.static_kernel"
    warning = Mock()
    monkeypatch.setattr(minicpmo_runner.logger, "warning_once", warning)
    unsupported = SimpleNamespace(STATIC_KERNEL_BLACKLIST=["StockKernel"])
    monkeypatch.setitem(sys.modules, module_name, unsupported)
    monkeypatch.delattr(compiler_interface, "_set_static_kernel_blacklist", raising=False)

    minicpmo_runner._install_talker_static_kernel_blacklist()

    warning.assert_called_once()
    assert "ScatterPaKvCache" in warning.call_args.args[0]
    assert unsupported.STATIC_KERNEL_BLACKLIST == ["StockKernel"]
    assert not hasattr(compiler_interface, "_set_static_kernel_blacklist")

    warning.reset_mock()
    monkeypatch.setitem(sys.modules, module_name, None)
    minicpmo_runner._install_talker_static_kernel_blacklist()
    warning.assert_called_once()

    assert not hasattr(compiler_interface, "_set_static_kernel_blacklist")


def test_optional_import_propagates_internal_import_failure(monkeypatch, tmp_path):
    package = tmp_path / "minicpmo_optional_probe"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "inner.py").write_text("import minicpmo_probe_missing_dependency\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    assert minicpmo_runner._optional_import("minicpmo_optional_probe.absent") is None
    with pytest.raises(ModuleNotFoundError, match="minicpmo_probe_missing_dependency"):
        minicpmo_runner._optional_import("minicpmo_optional_probe.inner")


@pytest.mark.parametrize(
    ("mode", "request_rope", "native_request", "expected_graph"),
    [
        ("turn", False, False, True),
        ("turn", True, False, False),
        ("duplex", True, True, True),
        ("duplex", False, False, False),
    ],
)
def test_thinker_prefill_graph_accepts_fixed_rope_turn(monkeypatch, mode, request_rope, native_request, expected_graph):
    runner = object.__new__(MiniCPMONPUARModelRunner)
    runner.model_config = SimpleNamespace(model_stage="llm", enforce_eager=False, session_mode=mode)
    runner.vllm_config = SimpleNamespace(model_config=runner.model_config)
    runner._visual_a16_prefill = False
    runner._minicpmo_native_rope_reqs = {"request"} if native_request else set()
    runner.model = SimpleNamespace(
        thinker=SimpleNamespace(
            rope_row_offsets=object() if request_rope else None,
            llm=SimpleNamespace(config=SimpleNamespace(rope_parameters={"rope_type": "yarn"})),
        ),
    )
    monkeypatch.setattr(runner, "_kstep_active", lambda: False)
    monkeypatch.setattr(minicpmo_runner, "_minicpmo_mixed_long_prefill", lambda *_: False)
    monkeypatch.setattr(OmniGPUModelRunner, "_call_model", lambda *_args, **_kwargs: "ordinary")
    monkeypatch.setattr(prefill_graph, "run_prefill", lambda *_args, **_kwargs: "graph")
    batch = SimpleNamespace(has_prefill=True, num_reqs=1, req_ids=["request"])
    assert runner._call_model({}, input_batch=batch, batch_desc=None) == ("graph" if expected_graph else "ordinary")


def test_thinker_sets_yarn_offset_above_native_context(monkeypatch):
    runner = object.__new__(MiniCPMONPUARModelRunner)
    runner._visual_a16_prefill = False
    runner._minicpmo_native_rope_reqs = set()
    offsets = np.zeros(2, dtype=np.int64)
    runner.model = SimpleNamespace(
        thinker=SimpleNamespace(rope_row_offsets=offsets, rope_long_offset=MINICPMO_NATIVE_ROPE_CONTEXT)
    )
    monkeypatch.setattr(NPUOmniARModelRunner, "add_requests", lambda *_: None)
    monkeypatch.setattr(minicpmo_runner, "async_tensor_h2d", lambda values, *, out: np.copyto(out, values))
    requests = [
        SimpleNamespace(
            req_id=req_id,
            sampling_params=SimpleNamespace(max_tokens=1),
            prompt_token_ids=range(prompt_length),
        )
        for req_id, prompt_length in (
            ("short", MINICPMO_NATIVE_ROPE_CONTEXT - 1),
            ("long", MINICPMO_NATIVE_ROPE_CONTEXT),
        )
    ]

    runner.add_requests(SimpleNamespace(scheduled_new_reqs=requests))
    runner._prepare_minicpmo_rope(
        SimpleNamespace(req_ids=["short", "long"], num_tokens_after_padding=2, query_start_loc_np=[0, 1, 2])
    )

    assert offsets.tolist() == [0, MINICPMO_NATIVE_ROPE_CONTEXT]


@pytest.mark.parametrize(
    ("size", "passed", "disabled", "expected"),
    [
        (129, {129}, False, False),
        (130, {130}, False, True),
        (140, {140, 12}, False, False),
        (160, {160}, False, True),
        (140, {141}, False, False),
        (140, {140}, True, False),
        (258, {258}, False, False),
    ],
)
def test_prefer_full_prefill_only_for_qualified_single_page_hits(size, passed, disabled, expected):
    from vllm_omni.platforms.npu.models.minicpmo_worker import MiniCPMONPUARWorker

    worker = object.__new__(MiniCPMONPUARWorker)
    worker.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(block_size=128))
    worker.model_runner = SimpleNamespace(_exact_prefill_passed=passed, _exact_prefill_disabled=disabled)
    assert worker._prefer_full_prefill(size) is expected


@pytest.mark.parametrize(("cache_enabled", "prefer_graph"), [(False, True), (True, False), (True, True)])
def test_turn_warmup_stops_at_first_unqualified_length(monkeypatch, cache_enabled, prefer_graph):
    from vllm_omni.platforms.npu.models.minicpmo_worker import MiniCPMONPUARWorker
    from vllm_omni.platforms.npu.worker.npu_ar_worker import NPUARWorker
    from vllm_omni.worker import triton_attention_warmup

    worker = object.__new__(MiniCPMONPUARWorker)
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(session_mode="turn", enforce_eager=False),
        cache_config=SimpleNamespace(enable_prefix_caching=cache_enabled, block_size=128),
        additional_config={"minicpmo_prefer_prefill_graph": prefer_graph},
        parallel_config=SimpleNamespace(world_size=1),
    )
    worker.model_runner = SimpleNamespace(
        _scheduler_ngram=True, max_num_tokens=8192, max_model_len=40960, lora_config=None, _exact_prefill_passed=set()
    )
    calls = []

    def warmup(worker, size):
        calls.append(size)
        if size < 131:
            worker.model_runner._exact_prefill_passed.add(size)

    monkeypatch.setattr(NPUARWorker, "compile_or_warm_up_model", lambda self: 42)
    monkeypatch.setattr(triton_attention_warmup, "_run_lone_prefill", warmup)
    assert worker.compile_or_warm_up_model() == 42
    if cache_enabled and prefer_graph:
        assert calls == [128, 129, 130, 131]
        assert worker.prefer_full_prefill(130)
        assert not worker.prefer_full_prefill(131)
    else:
        assert not calls
        assert getattr(worker, "prefer_full_prefill", None) is None
