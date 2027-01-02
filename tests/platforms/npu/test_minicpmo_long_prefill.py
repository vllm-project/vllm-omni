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
from vllm_omni.platforms.npu.models.minicpmo_runner import MiniCPMONPUARModelRunner
from vllm_omni.platforms.npu.worker import prefill_graph
from vllm_omni.platforms.npu.worker.npu_omni_model_runner import NPUOmniARModelRunner
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("custom_sizes", [None, [64, 128, 512]])
def test_duplex_preserves_resolved_full_buckets(monkeypatch, custom_sizes):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import plugin

    monkeypatch.setattr(plugin, "supports_colocated_npu_duplex_preparation", lambda device: True)
    mode = minicpmo_runner.CUDAGraphMode
    thinker = SimpleNamespace(
        model_config=SimpleNamespace(session_mode="duplex", enforce_eager=False),
        compilation_config_overridden=custom_sizes is not None,
        speculative_config_overridden=False,
        speculative_config=None,
        compilation_config=SimpleNamespace(
            cudagraph_mode=mode.FULL if custom_sizes else mode.FULL_DECODE_ONLY,
            prefill_cudagraph_capture_token_sizes=custom_sizes,
            max_prefill_cudagraph_capture_tokens=None,
            cudagraph_capture_sizes=[16, 32, 512],
        ),
    )
    plugin.MiniCPMO45DuplexPlugin._configure_colocated_thinker_graphs(thinker, 0)
    assert minicpmo_runner._configure_prefill_buckets(thinker) is None
    compilation = thinker.compilation_config
    assert compilation.cudagraph_mode == mode.FULL
    assert compilation.prefill_cudagraph_capture_token_sizes == (custom_sizes or [80, 96, 160, 240, 320, 400])
    assert compilation.cudagraph_capture_sizes == [16, 32, 512]
    assert compilation.max_prefill_cudagraph_capture_tokens is None


def test_missing_session_mode_leaves_full_grid_unchanged():
    compilation = SimpleNamespace(cudagraph_mode=minicpmo_runner.CUDAGraphMode.FULL)
    config = SimpleNamespace(model_config=SimpleNamespace(), compilation_config=compilation)
    assert minicpmo_runner._configure_prefill_buckets(config) is None


@pytest.mark.parametrize("compile_sizes", [["cudagraph_capture_sizes"], [8, 16, 24, 32, 512]])
def test_prefill_preserves_compiled_capture_sizes(compile_sizes):
    from vllm.config import CompilationConfig

    sizes = [8, 16, 24, 32, 512]
    compilation = CompilationConfig(
        cudagraph_mode=minicpmo_runner.CUDAGraphMode.FULL,
        compile_sizes=compile_sizes,
        max_cudagraph_capture_size=512,
        max_prefill_cudagraph_capture_tokens=512,
        cudagraph_capture_sizes=sizes.copy(),
        prefill_cudagraph_capture_token_sizes=sizes.copy(),
    )
    compilation.post_init_cudagraph_sizes()
    config = SimpleNamespace(
        model_config=SimpleNamespace(session_mode="turn"),
        compilation_config=compilation,
        parallel_config=SimpleNamespace(data_parallel_size=1, prefill_context_parallel_size=1),
    )
    replayable = minicpmo_runner._configure_prefill_buckets(config)
    assert compilation.prefill_cudagraph_capture_token_sizes == compilation.cudagraph_capture_sizes == sizes
    assert sorted(compilation.compile_sizes) == sizes
    assert 8 in replayable and 15 not in replayable and 512 not in replayable


@pytest.mark.parametrize("mode", [minicpmo_runner.CUDAGraphMode.NONE, minicpmo_runner.CUDAGraphMode.FULL_DECODE_ONLY])
def test_non_full_modes_keep_capture_sizes(mode):
    compilation = SimpleNamespace(
        cudagraph_mode=mode,
        prefill_cudagraph_capture_token_sizes=[8, 16, 512],
        cudagraph_capture_sizes=[8, 16, 512],
    )
    assert minicpmo_runner._configure_prefill_buckets(SimpleNamespace(compilation_config=compilation)) is None
    assert compilation.prefill_cudagraph_capture_token_sizes == compilation.cudagraph_capture_sizes == [8, 16, 512]


@pytest.mark.parametrize(
    "sizes", [[1, 2, 4, *range(8, 257, 8)], [1, 2, 4, *range(8, 100, 8), 101], [*range(8, 1025, 8)]]
)
def test_prefill_buckets_keep_alignment_and_capture_limit(sizes):
    compilation = SimpleNamespace(
        cudagraph_mode=minicpmo_runner.CUDAGraphMode.FULL,
        prefill_cudagraph_capture_token_sizes=sizes,
        cudagraph_capture_sizes=sizes,
        compile_sizes=[],
    )
    parallel = SimpleNamespace(data_parallel_size=1, prefill_context_parallel_size=1)
    minicpmo_runner._configure_prefill_buckets(
        SimpleNamespace(
            model_config=SimpleNamespace(session_mode="turn"), compilation_config=compilation, parallel_config=parallel
        )
    )
    buckets = compilation.prefill_cudagraph_capture_token_sizes
    assert len(buckets) <= len(sizes)
    assert buckets == compilation.cudagraph_capture_sizes
    assert buckets[-1] == compilation.max_prefill_cudagraph_capture_tokens == min(sizes[-1], 256)
    for length in range(1, buckets[-1] + 1):
        padded = next(n for n in buckets if n >= length)
        assert (length % 16 == 0) == (padded % 16 == 0)
        assert padded - length < 16


@pytest.mark.parametrize(("dp", "pcp"), [(2, 1), (1, 2)])
def test_coordinated_padding_bypasses_aligned_prefill(dp, pcp):
    config = SimpleNamespace(
        model_config=SimpleNamespace(session_mode="turn"),
        compilation_config=SimpleNamespace(
            cudagraph_mode=minicpmo_runner.CUDAGraphMode.FULL,
            prefill_cudagraph_capture_token_sizes=[16, 31, 32, 512],
            cudagraph_capture_sizes=[16, 31, 32, 512],
        ),
        parallel_config=SimpleNamespace(data_parallel_size=dp, prefill_context_parallel_size=pcp),
    )
    assert minicpmo_runner._configure_prefill_buckets(config) == frozenset()
    assert config.compilation_config.prefill_cudagraph_capture_token_sizes == [16, 31, 32, 512]
    assert config.compilation_config.cudagraph_capture_sizes == [16, 31, 32, 512]


@pytest.mark.parametrize(
    ("sizes", "decode_sizes"),
    [
        ([16, 48], None),
        ([16, 48], [8, 16, 32, 48]),
        ([16, 32, 48], None),
        ([1, 2, 4, *range(8, 257, 8)], None),
        ([512, 1024], None),
        ([512, 1024], [32, 64]),
    ],
)
def test_prefill_dispatch_preserves_capture_budget_and_alignment(monkeypatch, sizes, decode_sizes):
    import torch
    from vllm.v1.worker.gpu import cudagraph_utils as cg

    monkeypatch.setattr(cg, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    monkeypatch.setattr(cg.current_platform, "get_global_graph_pool", lambda: None)
    monkeypatch.setattr(cg, "is_breakable_cudagraph_enabled", lambda _: False)
    runner = object.__new__(MiniCPMONPUARModelRunner)
    runner.model_config = SimpleNamespace(model_stage="llm", session_mode="turn", max_model_len=40960)
    runner.parallel_config = SimpleNamespace(
        data_parallel_size=1, data_parallel_rank=0, tensor_parallel_size=1, prefill_context_parallel_size=1
    )
    runner.decode_query_len = 16
    runner._visual_a16_prefill = False
    mode = minicpmo_runner.CUDAGraphMode.FULL
    oversized = min(sizes) > 256
    config = SimpleNamespace(
        model_config=runner.model_config,
        parallel_config=runner.parallel_config,
        scheduler_config=SimpleNamespace(max_num_seqs=64 if oversized else 16),
        compilation_config=SimpleNamespace(
            cudagraph_mode=mode,
            prefill_cudagraph_capture_token_sizes=sizes,
            cudagraph_capture_sizes=decode_sizes or sizes,
            compile_sizes=[],
            decode_cudagraph_capture_request_sizes=[32, 64] if oversized else [1, 3],
        ),
    )
    runner._replayable_prefill_sizes = minicpmo_runner._configure_prefill_buckets(config)
    dense = sizes[-1] == 256
    if not dense:
        assert config.compilation_config.prefill_cudagraph_capture_token_sizes == sizes
    manager = runner.cudagraph_manager = cg.CudaGraphManager(config, torch.device("cpu"), mode, {16: 16})
    manager._graphs_captured = True
    assert len(manager._capture_descs[mode]) == len(sizes)
    if oversized:
        assert config.compilation_config.cudagraph_capture_sizes == (decode_sizes or sizes)
        for n in (1, 256, 512, 1024):
            assert runner._requires_eager_prefill(SimpleNamespace(has_prefill=True, num_tokens=n))
        assert not runner._requires_eager_prefill(SimpleNamespace(has_prefill=False, num_tokens=512))
        desc = manager.dispatch(32, 512, 16, 0)
        assert desc.cg_mode == mode and desc.num_tokens == 512
        return
    if dense:
        assert manager.dispatch(1, 8, None, 0).num_tokens == 15
        assert runner._replayable_prefill_sizes == frozenset(range(1, 257))
        return
    assert manager.dispatch(1, 17, None, 0).num_tokens == sizes[1]
    for n in (16, 17, 32, 47, 48):
        batch = SimpleNamespace(has_prefill=True, req_ids=["text"], num_tokens=n)
        desc, _ = runner._dispatch_batch_descriptor(
            num_reqs=1,
            num_toks=n,
            uniform_tok_count=None,
            num_active_loras=0,
            use_eager=runner._requires_eager_prefill(batch),
            max_query_len=None,
        )
        assert desc.cg_mode == (mode if n in sizes else minicpmo_runner.CUDAGraphMode.NONE)
        assert desc.num_tokens == n


@pytest.mark.parametrize(
    ("lengths", "prefilling", "stage", "expected"),
    [
        ([39958], [True], "llm", False),
        ([39958, 39925], [True, True], "llm", False),
        ([39958, 39925], [True, False], "llm", True),
        ([8192, 39925], [True, False], "llm", False),
        ([39958, 39925], [True, False], "tts", False),
    ],
)
def test_only_active_long_prefill_with_a_decode_peer_uses_eager(lengths, prefilling, stage, expected):
    runner = object.__new__(MiniCPMONPUARModelRunner)
    runner.model_config = SimpleNamespace(model_stage=stage)
    runner.vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_batched_tokens=8192))
    runner._visual_a16_prefill = False
    batch = SimpleNamespace(
        req_ids=[str(i) for i in range(len(lengths))],
        has_prefill=any(prefilling),
        is_prefilling_np=np.array(prefilling),
        prefill_len_np=np.array(lengths),
    )
    assert runner._requires_eager_prefill(batch) is expected


def test_visual_a16_prefill_bypasses_graph_and_restores_precision(monkeypatch):
    from vllm_omni.platforms.npu.models import minicpmo_visual_precision

    runner = object.__new__(MiniCPMONPUARModelRunner)
    runner.model_config = SimpleNamespace(model_stage="llm")
    runner._visual_a16_prefill = True
    runner._visual_a16_reqs = set()
    assert not runner._requires_eager_prefill(SimpleNamespace(has_prefill=True, req_ids=[]))
    runner._visual_a16_reqs.add("image")
    batch = SimpleNamespace(req_ids=["image"], has_prefill=True, is_dummy=False)
    assert runner._requires_eager_prefill(batch)

    def forward(*args, **kwargs):
        assert minicpmo_visual_precision.visual_prefill_active
        raise RuntimeError("forward failed")

    monkeypatch.setattr(NPUOmniARModelRunner, "_call_model", forward)
    with pytest.raises(RuntimeError, match="forward failed"):
        runner._call_model({}, input_batch=batch, batch_desc=None)
    assert not minicpmo_visual_precision.visual_prefill_active

    batch.has_prefill = False
    assert not runner._requires_eager_prefill(batch)
    batch.has_prefill = True
    batch.req_ids = ["text"]
    assert not runner._requires_eager_prefill(batch)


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
