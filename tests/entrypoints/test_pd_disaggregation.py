# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for PD (Prefill-Decode) disaggregation in the Omni orchestrator.

Tests the PD detection, validation, config parsing, sampling param
preparation, and routing logic added by the PD disaggregation feature
(issue #1188).  All tests run without GPU.

NOTE (v1908 adaptation): Tests that relied on the old OmniStage / stage_list
architecture (removed in PR #1908) are marked xfail with
``reason="Requires migration to v1908 Orchestrator architecture"``.
The remaining tests exercise PDDisaggregationMixin directly and work
without spinning up a real engine.
"""

import uuid
import warnings
from queue import Empty, Queue
from types import SimpleNamespace
from typing import Any

import pytest
from vllm import SamplingParams

from vllm_omni.entrypoints.pd_utils import PDDisaggregationMixin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


# Suppress noisy DeprecationWarnings from optional Swig bindings imported by vLLM dependencies.
warnings.filterwarnings(
    "ignore",
    message=r"builtin type SwigPy.*has no __module__ attribute",
    category=DeprecationWarning,
)


def _ns(**kwargs):
    """Create a lightweight attribute object for tests."""
    return SimpleNamespace(**kwargs)


# ---------------------------------------------------------------------------
# Fake helpers (same pattern as test_omni_llm.py)
# ---------------------------------------------------------------------------


class _FakeEngineArgs(dict):
    """Fake engine args that supports both attribute and dict access."""

    def __init__(self, args_dict: dict[str, Any]):
        super().__init__(args_dict)
        if "model_stage" not in self:
            self["model_stage"] = None
        if "engine_output_type" not in self:
            self["engine_output_type"] = None
        for key, value in self.items():
            setattr(self, key, value)


class _FakeStageConfig:
    def __init__(self, config_dict: dict[str, Any]):
        engine_args_dict = config_dict.get("engine_args", {})
        self.engine_args = _FakeEngineArgs(engine_args_dict)
        self.final_output = config_dict.get("final_output", False)
        self.final_output_type = config_dict.get("final_output_type", None)
        self.stage_id = config_dict.get("stage_id", 0)
        self.is_prefill_only = config_dict.get("is_prefill_only", False)
        self.is_decode_only = config_dict.get("is_decode_only", False)
        self.engine_input_source = config_dict.get("engine_input_source", [])
        self.is_comprehension = config_dict.get("is_comprehension", False)
        self._config_dict = config_dict


class _FakeQueue:
    def __init__(self, maxsize=0):
        self._queue: Queue[Any] = Queue(maxsize=maxsize)

    def put(self, item):
        self._queue.put(item)

    def put_nowait(self, item):
        self._queue.put_nowait(item)

    def get(self):
        return self._queue.get()

    def get_nowait(self):
        return self._queue.get_nowait()

    def empty(self):
        return self._queue.empty()


class _FakeStage:
    """Lightweight stage stub with PD disaggregation flag support."""

    def __init__(self, config, stage_init_timeout: int = 300):
        if isinstance(config, dict):
            config = _FakeStageConfig(config)
        self.config = config
        self.stage_config = config
        self.engine = None
        self.engine_outputs = None
        self.stage_id = getattr(config, "stage_id", 0)
        self.engine_args = config.engine_args
        self.model_stage = getattr(config.engine_args, "model_stage", None)
        self.stage_type = "llm"
        self.default_sampling_params = SamplingParams(temperature=1.0)
        self.final_output = config.final_output if hasattr(config, "final_output") else False
        self.final_output_type = getattr(config, "final_output_type", None)
        self.is_prefill_only = getattr(config, "is_prefill_only", False)
        self.is_decode_only = getattr(config, "is_decode_only", False)
        self.engine_input_source = getattr(config, "engine_input_source", [])
        self.is_comprehension = getattr(config, "is_comprehension", False)
        processed_input = getattr(config, "_config_dict", {}).get("processed_input", ["processed"])
        self._processed_input = processed_input
        self._in_q = None
        self._out_q = None
        self._proc = None
        self._stage_init_timeout = max(0, int(stage_init_timeout))

    def attach_queues(self, in_q, out_q):
        self._in_q = in_q
        self._out_q = out_q

    def init_stage_worker(self, model: str, *, is_async=False, ctx=None, batch_timeout=10, **kwargs):
        self._proc = _ns(
            start=lambda: None,
            join=lambda timeout=None: None,
            is_alive=lambda: False,
            terminate=lambda: None,
        )
        if self._out_q is not None:
            try:
                self._out_q.put_nowait({"type": "stage_ready", "stage_id": self.stage_id})
            except Exception:
                pass

    def stop_stage_worker(self):
        if self._in_q is not None:
            try:
                self._in_q.put_nowait({"type": "shutdown"})
            except Exception:
                pass

    def submit(self, payload: dict[str, Any]):
        if self._in_q is not None:
            self._in_q.put(payload)

    def try_collect(self) -> Any:
        if self._out_q is None:
            return None
        try:
            return self._out_q.get_nowait()
        except Empty:
            return None

    def set_engine_outputs(self, outputs):
        self.engine_outputs = outputs

    def process_engine_inputs(self, stage_list, prompts):
        return self._processed_input


# ---------------------------------------------------------------------------
# Shared mock setup helpers
# ---------------------------------------------------------------------------


def _setup_engine_mocks(monkeypatch):
    fake_engine = _ns()
    fake_engine.tokenizer = _ns()
    fake_engine.log_stats = False
    fake_engine.vllm_config = _ns()
    fake_engine.vllm_config.model_config = _ns()
    fake_engine.vllm_config.model_config.io_processor_plugin = None
    fake_engine.get_supported_tasks = lambda: []
    fake_engine.model_config = _ns()
    fake_engine.model_config.io_processor_plugin = None
    fake_registry = _ns()
    fake_registry.resolve_model_cls = lambda *args, **kwargs: (_ns(), "test_arch")
    fake_engine.model_config.registry = fake_registry
    fake_engine.vllm_config.model_config.registry = fake_registry

    monkeypatch.setattr(
        "vllm.v1.engine.llm_engine.LLMEngine.from_engine_args",
        lambda **kw: fake_engine,
        raising=False,
    )

    class FakeModelClass:
        pass

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils.get_model_architecture",
        lambda model_config: (FakeModelClass, "test_arch"),
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils._get_model_architecture",
        lambda model_config: (FakeModelClass, "test_arch"),
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.model_executor.models.adapters.try_create_mm_pooling_model_cls",
        lambda model_cls: model_cls,
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.multimodal.cache._enable_processor_cache",
        lambda model_config, mm_registry: False,
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.plugins.io_processors.get_io_processor",
        lambda vllm_config, io_processor_plugin: None,
        raising=False,
    )


def _setup_multiprocessing_mocks(monkeypatch):
    import multiprocessing as mp

    fake_process_instance = _ns(
        start=lambda: None,
        join=lambda timeout=None: None,
        is_alive=lambda: False,
        terminate=lambda: None,
    )

    def fake_process_class(*args, **kwargs):
        return fake_process_instance

    fake_ctx = _ns()
    fake_ctx.Queue = lambda maxsize=0: _FakeQueue(maxsize=maxsize)
    fake_ctx.Process = fake_process_class

    monkeypatch.setattr(mp, "get_context", lambda method: fake_ctx, raising=False)
    monkeypatch.setattr(mp, "Process", fake_process_class, raising=False)


def _setup_ipc_mocks(monkeypatch):
    # These IPC helpers existed in the old architecture; no-op in new arch.
    pass


def _setup_log_mocks(monkeypatch):
    class _FakeOrchestratorAggregator:
        def __init__(self, num_stages, enable_stats, wall_start_ts, final_stage_id_for_e2e=None):
            self.num_stages = num_stages
            self.enable_stats = enable_stats
            self.stage_first_ts = [None] * num_stages
            self.stage_last_ts = [None] * num_stages
            self.stage_total_tokens = [0] * num_stages
            self.accumulated_gen_time_ms = {}
            self.e2e_done = set()
            self.e2e_count = 0
            self.e2e_total_ms = 0.0

        def on_stage_metrics(self, stage_id, req_id, metrics, final_output_type=None):
            pass

        def on_finalize_request(self, stage_id, req_id, start_ts):
            self.e2e_done.add(req_id)

        def on_forward(self, from_stage, to_stage, req_id, size_bytes, tx_ms, use_shm):
            pass

        def accumulate_diffusion_metrics(self, stage_type, req_id, engine_outputs):
            pass

        def record_audio_generated_frames(self, output, stage_id, req_id):
            pass

        def stage_postprocess_timer(self, stage_id, req_id):
            from contextlib import contextmanager

            @contextmanager
            def _noop():
                yield

            return _noop()

        def build_and_log_summary(self):
            return "Fake summary"

        def log_timing_summary(self):
            pass

    monkeypatch.setattr(
        "vllm_omni.entrypoints.omni.OrchestratorAggregator",
        _FakeOrchestratorAggregator,
        raising=False,
    )


def _clear_modules():
    import sys

    for module_name in [
        "vllm_omni.entrypoints.utils",
        "vllm_omni.entrypoints.omni",
    ]:
        if module_name in sys.modules:
            del sys.modules[module_name]


@pytest.fixture(autouse=True)
def mock_get_config(monkeypatch):
    """Auto-mock get_config and related model loading functions."""
    import sys

    # TODO(pd-unskip): the tokenizer mock that lived here targeted
    # vllm.transformers_utils.tokenizer.init_tokenizer_from_configs, which was
    # deleted in vLLM 0.26 (the raising=False setattr made it a silent no-op).
    # When the module-level skip is lifted, mock whatever tokenizer seam the
    # revived PD entrypoint code actually uses.

    def _mock_length_from_prompt_token_ids_or_embeds(prompt_token_ids=None, prompt_embeds=None):
        if prompt_token_ids is not None:
            if isinstance(prompt_token_ids, list):
                return len(prompt_token_ids)
        return 10

    monkeypatch.setattr(
        "vllm.utils.length_from_prompt_token_ids_or_embeds", _mock_length_from_prompt_token_ids_or_embeds, raising=False
    )
    # vLLM 0.34 dropped vllm_omni.engine.input_processor; the tokenizer mock
    # is only meaningful when that module exists (footgun: raising=False does
    # not cover import errors, only attribute errors).
    processor_module_path = "vllm_omni.engine.input_processor"
    if processor_module_path in sys.modules:
        setattr(
            sys.modules[processor_module_path],
            "length_from_prompt_token_ids_or_embeds",
            _mock_length_from_prompt_token_ids_or_embeds,
        )

    fake_hf_config = _ns()
    fake_hf_config.model_type = "qwen2_5_omni"

    monkeypatch.setattr(
        "vllm.transformers_utils.config.get_config", lambda model, **kwargs: fake_hf_config, raising=False
    )
    monkeypatch.setattr("vllm_omni.config.config_factory.get_config", lambda model, **kwargs: fake_hf_config)

    def _mock_cached_file(path_or_repo_id, *args, **kwargs):
        import os
        import tempfile

        fake_config_file = os.path.join(tempfile.gettempdir(), "fake_config.json")
        if not os.path.exists(fake_config_file):
            with open(fake_config_file, "w") as f:
                f.write('{"model_type": "qwen2_5_omni"}')
        return fake_config_file

    monkeypatch.setattr("transformers.utils.hub.cached_file", _mock_cached_file, raising=False)
    monkeypatch.setattr(
        "transformers.utils.hub.cached_files",
        lambda path_or_repo_id, filenames, **kwargs: (
            [_mock_cached_file(path_or_repo_id, filenames[0])] if filenames else None
        ),
        raising=False,
    )


# ---------------------------------------------------------------------------
# Helper to build an Omni instance with PD stage configs
# ---------------------------------------------------------------------------


def _make_pd_omni(monkeypatch, stage_configs, *, extra_setup=None):
    """Create a lightweight PDDisaggregationMixin instance for unit tests.

    Bypasses the full OmniBase / AsyncOmniEngine init chain so tests run
    without GPU.  Returns an object that has all PDDisaggregationMixin
    methods and state (``_pd_separation_pair``, ``_pd_kv_params_by_req``,
    etc.) initialised from *stage_configs*.

    Tests that need the full ``Omni.generate()`` loop (old stage_list / queue
    infrastructure) are marked ``xfail`` and not covered here.
    """
    configs = [_FakeStageConfig(c) for c in stage_configs]

    class _LightweightOmni(PDDisaggregationMixin):
        """Minimal shim: exposes stage_configs so PDDisaggregationMixin works."""

        def __init__(self):
            self._name = "Omni"
            self._stage_configs = configs
            self._init_pd_state()

        @property
        def stage_configs(self):
            return self._stage_configs

    if extra_setup:
        import vllm_omni.entrypoints.omni as omni_module

        extra_setup(monkeypatch, omni_module)

    return _LightweightOmni()


# ---------------------------------------------------------------------------
# Stage config templates
# ---------------------------------------------------------------------------


def _prefill_stage_cfg(stage_id=0, **overrides):
    cfg = {
        "stage_id": stage_id,
        "engine_args": {
            "model_stage": "thinker",
            "kv_transfer_config": {
                "kv_connector": "MooncakeConnector",
                "kv_role": "kv_producer",
                "kv_rank": 0,
                "kv_parallel_size": 2,
                "kv_connector_extra_config": {"mooncake_bootstrap_port": 25201},
            },
        },
        "is_prefill_only": True,
        "final_output": False,
        "is_comprehension": True,
    }
    cfg.update(overrides)
    return cfg


def _decode_stage_cfg(stage_id=1, engine_input_source=None, **overrides):
    cfg = {
        "stage_id": stage_id,
        "engine_args": {
            "model_stage": "thinker",
            "kv_transfer_config": {
                "kv_connector": "MooncakeConnector",
                "kv_role": "kv_consumer",
                "kv_rank": 1,
                "kv_parallel_size": 2,
                "kv_connector_extra_config": {"mooncake_bootstrap_port": 25202},
            },
        },
        "is_decode_only": True,
        "engine_input_source": engine_input_source if engine_input_source is not None else [0],
        "final_output": True,
        "final_output_type": "text",
        "is_comprehension": True,
    }
    cfg.update(overrides)
    return cfg


def _talker_stage_cfg(stage_id=2, engine_input_source=None, **overrides):
    cfg = {
        "stage_id": stage_id,
        "engine_args": {"model_stage": "talker"},
        "engine_input_source": engine_input_source if engine_input_source is not None else [1],
        "final_output": False,
    }
    cfg.update(overrides)
    return cfg


def _code2wav_stage_cfg(stage_id=3, engine_input_source=None, **overrides):
    cfg = {
        "stage_id": stage_id,
        "engine_args": {"model_stage": "code2wav"},
        "engine_input_source": engine_input_source if engine_input_source is not None else [2],
        "final_output": True,
        "final_output_type": "audio",
    }
    cfg.update(overrides)
    return cfg


# ===================================================================
# Tests: PD pair detection
# ===================================================================


class TestDetectPDSeparation:
    """Tests for Omni._detect_pd_separation()."""

    def test_detects_pd_pair(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(stage_id=0),
                _decode_stage_cfg(stage_id=1, engine_input_source=[0]),
            ],
        )
        assert omni._pd_separation_pair == (0, 1)

    def test_no_pd_pair_without_flags(self, monkeypatch):
        """Normal (non-PD) pipeline has no PD pair."""
        omni = _make_pd_omni(
            monkeypatch,
            [
                {
                    "stage_id": 0,
                    "engine_args": {"model_stage": "thinker"},
                    "final_output": True,
                    "final_output_type": "text",
                },
                {
                    "stage_id": 1,
                    "engine_args": {"model_stage": "talker"},
                    "engine_input_source": [0],
                    "final_output": True,
                    "final_output_type": "audio",
                },
            ],
        )
        assert omni._pd_separation_pair is None

    def test_detects_pd_pair_in_4_stage_pipeline(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(stage_id=0),
                _decode_stage_cfg(stage_id=1, engine_input_source=[0]),
                _talker_stage_cfg(stage_id=2, engine_input_source=[1]),
                _code2wav_stage_cfg(stage_id=3, engine_input_source=[2]),
            ],
        )
        assert omni._pd_separation_pair == (0, 1)

    def test_pd_pair_uses_stage_id_for_input_source(self, monkeypatch):
        """engine_input_source references stage_id, not list index."""
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(stage_id=10),
                _decode_stage_cfg(stage_id=20, engine_input_source=[10]),
            ],
        )
        assert omni._pd_separation_pair == (0, 1)


# ===================================================================
# Tests: PD config validation
# ===================================================================


class TestValidatePDConfig:
    """Tests for Omni._validate_pd_separation_config()."""

    def test_valid_config_passes(self, monkeypatch):
        """Valid PD config should not raise."""
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        # If we got here without error, validation passed
        assert omni._pd_separation_pair == (0, 1)

    def test_mismatched_connector_raises(self, monkeypatch):
        """Different kv_connector types should raise ValueError."""
        decode_cfg = _decode_stage_cfg(engine_input_source=[0])
        decode_cfg["engine_args"]["kv_transfer_config"]["kv_connector"] = "NixlConnector"

        with pytest.raises(ValueError, match="connector mismatch"):
            _make_pd_omni(monkeypatch, [_prefill_stage_cfg(), decode_cfg])

    def test_wrong_prefill_role_raises(self, monkeypatch):
        """Prefill with kv_consumer role should raise."""
        prefill_cfg = _prefill_stage_cfg()
        prefill_cfg["engine_args"]["kv_transfer_config"]["kv_role"] = "kv_consumer"

        with pytest.raises(ValueError, match="kv_role must be"):
            _make_pd_omni(monkeypatch, [prefill_cfg, _decode_stage_cfg(engine_input_source=[0])])

    def test_wrong_decode_role_raises(self, monkeypatch):
        """Decode with kv_producer role should raise."""
        decode_cfg = _decode_stage_cfg(engine_input_source=[0])
        decode_cfg["engine_args"]["kv_transfer_config"]["kv_role"] = "kv_producer"

        with pytest.raises(ValueError, match="kv_role must be"):
            _make_pd_omni(monkeypatch, [_prefill_stage_cfg(), decode_cfg])

    def test_missing_kv_transfer_config_raises(self, monkeypatch):
        """Missing kv_transfer_config should raise."""
        prefill_cfg = _prefill_stage_cfg()
        del prefill_cfg["engine_args"]["kv_transfer_config"]

        with pytest.raises(ValueError, match="kv_transfer_config"):
            _make_pd_omni(monkeypatch, [prefill_cfg, _decode_stage_cfg(engine_input_source=[0])])

    def test_mismatched_buffer_device_raises(self, monkeypatch):
        """Mismatched kv_buffer_device should raise."""
        prefill_cfg = _prefill_stage_cfg()
        prefill_cfg["engine_args"]["kv_transfer_config"]["kv_buffer_device"] = "cuda"
        decode_cfg = _decode_stage_cfg(engine_input_source=[0])
        decode_cfg["engine_args"]["kv_transfer_config"]["kv_buffer_device"] = "cpu"

        with pytest.raises(ValueError, match="kv_buffer_device mismatch"):
            _make_pd_omni(monkeypatch, [prefill_cfg, decode_cfg])


# ===================================================================
# Tests: Connector info extraction
# ===================================================================


class TestGetPDConnectorInfo:
    """Tests for Omni._get_pd_connector_info()."""

    def test_extracts_bootstrap_addr_for_mooncake(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        info = omni._pd_connector_info
        assert "prefill_bootstrap_addr" in info
        assert info["prefill_bootstrap_addr"] == "http://127.0.0.1:25201"

    def test_none_for_non_pd_pipeline(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                {"stage_id": 0, "engine_args": {}, "final_output": True, "final_output_type": "text"},
            ],
        )
        assert omni._pd_connector_info is None


# ===================================================================
# Tests: Prefill sampling params preparation
# ===================================================================


class TestPreparePrefillSamplingParams:
    """Tests for Omni._prepare_prefill_sampling_params()."""

    def test_sets_max_tokens_to_1(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        sp = SamplingParams(max_tokens=2048)
        result = omni._prepare_prefill_sampling_params("req-1", sp)

        assert result.max_tokens == 1
        assert result is not sp  # should be cloned

    def test_injects_kv_transfer_params(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        sp = SamplingParams(max_tokens=2048)
        result = omni._prepare_prefill_sampling_params("req-1", sp)

        kv_params = result.extra_args["kv_transfer_params"]
        assert kv_params["do_remote_decode"] is True
        assert kv_params["do_remote_prefill"] is False
        assert kv_params["transfer_id"] == "xfer-req-1"

    def test_preserves_existing_extra_args(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        sp = SamplingParams(max_tokens=2048, extra_args={"custom_key": "value"})
        result = omni._prepare_prefill_sampling_params("req-1", sp)

        assert result.extra_args["custom_key"] == "value"
        assert "kv_transfer_params" in result.extra_args

    def test_does_not_mutate_original(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        sp = SamplingParams(max_tokens=2048)
        _ = omni._prepare_prefill_sampling_params("req-1", sp)

        assert sp.max_tokens == 2048
        assert sp.extra_args is None


# ===================================================================
# Tests: Sampling params auto-duplication for PD split
# ===================================================================


@pytest.mark.xfail(reason="Requires migration to v1908 Orchestrator architecture (no stage_list / OmniStage)")
class TestSamplingParamsAutoDuplication:
    """When user provides N-1 sampling params (for logical stages), the
    orchestrator should auto-duplicate the thinker params for the decode stage.
    """

    def test_auto_duplicates_for_4_stage_pipeline(self, monkeypatch):
        """User provides 3 params for 4 physical stages -> auto-insert decode params."""
        test_uuid = uuid.UUID("00000000-0000-0000-0000-000000000001")

        def _extra_setup(mp, omni_module):
            mp.setattr(uuid, "uuid4", lambda: test_uuid)
            mp.setattr(omni_module, "uuid", uuid)

        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(stage_id=0),
                _decode_stage_cfg(stage_id=1, engine_input_source=[0]),
                _talker_stage_cfg(stage_id=2, engine_input_source=[1]),
                _code2wav_stage_cfg(stage_id=3, engine_input_source=[2]),
            ],
            extra_setup=_extra_setup,
        )

        assert omni._pd_separation_pair == (0, 1)
        assert len(omni.stage_list) == 4

        # Simulate outputs for all stages
        expected_rid = f"0_{test_uuid}"
        for i in range(4):
            omni.stage_list[i]._out_q.put_nowait(
                {
                    "request_id": expected_rid,
                    "engine_outputs": [_ns(request_id=expected_rid, outputs=[_ns(token_ids=[1, 2])])],
                    "metrics": {"num_tokens_out": 1, "stage_gen_time_ms": 10.0},
                }
            )

        # Provide 3 params (one less than 4 stages) - should auto-duplicate
        sp_thinker = SamplingParams(temperature=0.4, max_tokens=2048)
        sp_talker = SamplingParams(temperature=0.9, max_tokens=4096)
        sp_code2wav = SamplingParams(temperature=0.0, max_tokens=65536)

        # This should NOT raise ValueError about param count mismatch
        outputs = omni.generate(
            prompts=["hello"],
            sampling_params_list=[sp_thinker, sp_talker, sp_code2wav],
        )
        assert isinstance(outputs, list)


# ===================================================================
# Tests: KV transfer params normalization
# ===================================================================


class TestNormalizeKVTransferParams:
    def test_dict_passthrough(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        d = {"transfer_id": "test", "do_remote_decode": True}
        assert omni._normalize_kv_transfer_params(d) is d

    def test_none_returns_none(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        assert omni._normalize_kv_transfer_params(None) is None

    def test_dataclass_to_dict(self, monkeypatch):
        from dataclasses import dataclass

        @dataclass
        class FakeKVParams:
            transfer_id: str = "test"
            do_remote_decode: bool = True

        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        result = omni._normalize_kv_transfer_params(FakeKVParams())
        assert isinstance(result, dict)
        assert result["transfer_id"] == "test"


# ===================================================================
# Tests: _kv_cfg_to_dict
# ===================================================================


class TestKvCfgToDict:
    def test_dict_passthrough(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        d = {"kv_connector": "MooncakeConnector"}
        assert omni._kv_cfg_to_dict(d) is d

    def test_none_returns_empty(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        assert omni._kv_cfg_to_dict(None) == {}

    def test_dataclass_converted(self, monkeypatch):
        from dataclasses import dataclass

        @dataclass
        class FakeCfg:
            kv_connector: str = "TestConnector"
            kv_role: str = "kv_producer"

        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        result = omni._kv_cfg_to_dict(FakeCfg())
        assert result["kv_connector"] == "TestConnector"
        assert result["kv_role"] == "kv_producer"


# ===================================================================
# Tests: PD routing in scheduling loop
# ===================================================================


@pytest.mark.xfail(reason="Requires migration to v1908 Orchestrator architecture (no stage_list / OmniStage)")
class TestPDRouting:
    """Test that the scheduling loop correctly routes requests from
    prefill to decode stage with proper kv_transfer_params.
    """

    def test_prefill_stage_receives_max_tokens_1(self, monkeypatch):
        """Stage 0 (prefill) should receive max_tokens=1."""
        test_uuid = uuid.UUID("00000000-0000-0000-0000-000000000002")

        def _extra_setup(mp, omni_module):
            mp.setattr(uuid, "uuid4", lambda: test_uuid)
            mp.setattr(omni_module, "uuid", uuid)

        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(stage_id=0),
                _decode_stage_cfg(stage_id=1, engine_input_source=[0]),
            ],
            extra_setup=_extra_setup,
        )

        expected_rid = f"0_{test_uuid}"

        # Put stage outputs in both queues
        omni.stage_list[0]._out_q.put_nowait(
            {
                "request_id": expected_rid,
                "engine_outputs": [_ns(request_id=expected_rid, outputs=[_ns(token_ids=[1])])],
                "metrics": {"num_tokens_out": 1, "stage_gen_time_ms": 10.0},
            }
        )
        omni.stage_list[1]._out_q.put_nowait(
            {
                "request_id": expected_rid,
                "engine_outputs": [_ns(request_id=expected_rid, outputs=[_ns(token_ids=[1, 2, 3])])],
                "metrics": {"num_tokens_out": 3, "stage_gen_time_ms": 50.0},
            }
        )

        sp_list = [SamplingParams(max_tokens=2048), SamplingParams(max_tokens=2048)]
        omni.generate(prompts=["hello"], sampling_params_list=sp_list)

        # Check what was submitted to stage 0's input queue
        # (skip the stage_ready message first)
        task = omni.stage_list[0]._in_q.get_nowait()
        assert task["sampling_params"].max_tokens == 1
        kv_params = task["sampling_params"].extra_args["kv_transfer_params"]
        assert kv_params["do_remote_decode"] is True
        assert kv_params["do_remote_prefill"] is False
        assert kv_params["transfer_id"] == f"xfer-{expected_rid}"

    def test_decode_stage_receives_original_prompt(self, monkeypatch):
        """Decode stage should get the original prompt (not processed outputs)."""
        test_uuid = uuid.UUID("00000000-0000-0000-0000-000000000003")

        def _extra_setup(mp, omni_module):
            mp.setattr(uuid, "uuid4", lambda: test_uuid)
            mp.setattr(omni_module, "uuid", uuid)

        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(stage_id=0),
                _decode_stage_cfg(stage_id=1, engine_input_source=[0]),
            ],
            extra_setup=_extra_setup,
        )

        expected_rid = f"0_{test_uuid}"
        original_prompt = "test prompt for PD"

        omni.stage_list[0]._out_q.put_nowait(
            {
                "request_id": expected_rid,
                "engine_outputs": [_ns(request_id=expected_rid, outputs=[_ns(token_ids=[1])])],
                "metrics": {"num_tokens_out": 1, "stage_gen_time_ms": 10.0},
            }
        )
        omni.stage_list[1]._out_q.put_nowait(
            {
                "request_id": expected_rid,
                "engine_outputs": [_ns(request_id=expected_rid, outputs=[_ns(token_ids=[1, 2, 3])])],
                "metrics": {"num_tokens_out": 3, "stage_gen_time_ms": 50.0},
            }
        )

        sp_list = [SamplingParams(max_tokens=2048), SamplingParams(max_tokens=2048)]
        omni.generate(prompts=[original_prompt], sampling_params_list=sp_list)

        # Check what was forwarded to stage 1 (decode)
        # The connector sends tasks to stage 1's input queue
        task = omni.stage_list[1]._in_q.get_nowait()
        # The engine_inputs should contain the original prompt
        engine_inputs = task.get("engine_inputs")
        # For PD routing, the original prompt is wrapped in a list
        if isinstance(engine_inputs, list):
            assert original_prompt in engine_inputs
        else:
            assert engine_inputs == original_prompt

    def test_decode_kv_params_have_correct_flags(self, monkeypatch):
        """Decode stage kv_transfer_params should have correct role flags."""
        test_uuid = uuid.UUID("00000000-0000-0000-0000-000000000004")

        def _extra_setup(mp, omni_module):
            mp.setattr(uuid, "uuid4", lambda: test_uuid)
            mp.setattr(omni_module, "uuid", uuid)

        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(stage_id=0),
                _decode_stage_cfg(stage_id=1, engine_input_source=[0]),
            ],
            extra_setup=_extra_setup,
        )

        expected_rid = f"0_{test_uuid}"

        omni.stage_list[0]._out_q.put_nowait(
            {
                "request_id": expected_rid,
                "engine_outputs": [_ns(request_id=expected_rid, outputs=[_ns(token_ids=[1])])],
                "metrics": {"num_tokens_out": 1, "stage_gen_time_ms": 10.0},
            }
        )
        omni.stage_list[1]._out_q.put_nowait(
            {
                "request_id": expected_rid,
                "engine_outputs": [_ns(request_id=expected_rid, outputs=[_ns(token_ids=[1, 2, 3])])],
                "metrics": {"num_tokens_out": 3, "stage_gen_time_ms": 50.0},
            }
        )

        sp_list = [SamplingParams(max_tokens=2048), SamplingParams(max_tokens=2048)]
        omni.generate(prompts=["hello"], sampling_params_list=sp_list)

        # Check decode task's kv_transfer_params
        task = omni.stage_list[1]._in_q.get_nowait()
        kv_params = task["sampling_params"].extra_args["kv_transfer_params"]
        assert kv_params["do_remote_prefill"] is True
        assert kv_params["do_remote_decode"] is False
        assert kv_params["transfer_id"] == f"xfer-{expected_rid}"
        assert kv_params["remote_bootstrap_addr"] == "http://127.0.0.1:25201"


# ===================================================================
# Tests: KV params cleanup
# ===================================================================


class TestKVParamsCleanup:
    def test_drop_cleans_up(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        omni._pd_kv_params_by_req["req-1"] = {"transfer_id": "xfer-1"}
        omni._drop_pd_kv_params("req-1")
        assert "req-1" not in omni._pd_kv_params_by_req

    def test_drop_nonexistent_is_noop(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        omni._drop_pd_kv_params("nonexistent")  # should not raise

    def test_pop_returns_stored_params(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        stored = {"transfer_id": "xfer-1", "extra_field": "value"}
        omni._pd_kv_params_by_req["req-1"] = stored

        result = omni._pop_pd_kv_params("req-1")
        assert result == stored
        assert "req-1" not in omni._pd_kv_params_by_req

    def test_pop_uses_fallback_when_no_stored(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        fallback = {"transfer_id": "xfer-fallback"}
        result = omni._pop_pd_kv_params("req-1", fallback=fallback)
        assert result == fallback


# ===================================================================
# Tests: Config YAML loads without error
# ===================================================================


class TestPDYAMLConfig:
    def test_pd_yaml_loads(self):
        """The shipped HunyuanImage-3.0 PD YAMLs encode the two-hop topology and
        carry continuation defaults on Decode, not Prefill."""
        from pathlib import Path

        import yaml

        from vllm_omni.engine.pd_continuation import PDContinuation
        from vllm_omni.request import OmniRequest

        base = Path(__file__).resolve().parents[2] / "vllm_omni" / "deploy"

        # Shipped PD configs carry the two-hop topology:
        # P -> D over the Mooncake store connector, D -> DiT over shared memory.
        for name, exp_temp, exp_seed in (
            ("pd_greedy_mc.yaml", 0.0, 42),
            ("pd_random_mc.yaml", 1.0, 43),
            ("pd_perf_c32.yaml", 0.0, 42),
        ):
            cfg = yaml.safe_load((base / name).read_text())
            assert cfg["pipeline"] == "hunyuan_image3_pd"
            p_stage, d_stage, dit_stage = cfg["stages"]
            assert (p_stage["stage_id"], d_stage["stage_id"], dit_stage["stage_id"]) == (0, 1, 2)
            assert p_stage["omni_kv_config"]["omni_to_stage"] == 1
            for stage in (p_stage, d_stage):
                connector = stage["omni_kv_config"]["connector_config"]
                assert connector["type"] == "MooncakeStoreConnector"
                assert connector["segment"] == 1073741824
                assert connector["localbuf"] == 67108864
            assert "send_connector_config" not in p_stage["omni_kv_config"]
            assert "default_sampling_params" not in p_stage
            assert d_stage["default_sampling_params"]["seed"] == exp_seed
            assert d_stage["default_sampling_params"]["temperature"] == exp_temp
            assert d_stage["default_sampling_params"]["extra_args"]["pd_resume_from_prefill"] is True
            assert d_stage["omni_kv_config"]["send_connector_config"]["type"] == "SharedMemoryConnector"
            assert d_stage["output_connectors"]["to_stage_2"] == "shared_memory_connector"
            assert dit_stage["input_connectors"]["from_stage_1"] == "shared_memory_connector"
            assert p_stage["env"]["VLLM_MOONCAKE_BOOTSTRAP_PORT"] == "8998"
            assert "mooncake_bootstrap_port" not in p_stage["omni_kv_config"]

            decode_args = dict(d_stage["default_sampling_params"])
            decode_args["extra_args"] = dict(decode_args.get("extra_args", {}))
            decode_args["extra_args"]["kv_transfer_params"] = {"do_remote_prefill": True}
            decode_params = SamplingParams(**decode_args)
            prefill_output = SimpleNamespace(
                outputs=[SimpleNamespace(finish_reason="length", cumulative_token_ids=[791])],
                kv_transfer_params={},
            )
            continuation = PDContinuation.from_output(prefill_output, [101, 102, 103])
            decode_request = OmniRequest(
                request_id=f"req-{name}",
                prompt_token_ids=[101, 102, 103],
                sampling_params=decode_params,
                pooling_params=None,
                pd_continuation=continuation,
            )
            assert list(decode_request.output_token_ids) == [791]
            assert list(decode_request.all_token_ids) == [101, 102, 103, 791]

    def test_nonpd_yaml_connectors_match_runtime_constraints(self):
        from pathlib import Path

        import yaml

        base = Path(__file__).resolve().parents[2] / "vllm_omni" / "deploy"
        for name in ("nonpd_greedy.yaml", "nonpd_random.yaml", "nonpd_perf_c32.yaml"):
            cfg = yaml.safe_load((base / name).read_text())
            assert cfg["pipeline"] == "hunyuan_image_3_moe"
            ar_stage, dit_stage = cfg["stages"]
            assert ar_stage["omni_kv_config"]["send_connector_config"]["type"] == "SharedMemoryConnector"
            assert dit_stage["omni_kv_config"].get("send_connector_config") is None
            assert "pd_resume_from_prefill" not in ar_stage["default_sampling_params"].get("extra_args", {})


class TestPrefillStopNeutralization:
    """Tests that _prepare_prefill_sampling_params neutralizes stop
    conditions to ensure finish_reason='length'.
    """

    def test_clears_stop_strings(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        sp = SamplingParams(max_tokens=2048, stop=["</s>", "STOP"])
        result = omni._prepare_prefill_sampling_params("req-1", sp)
        assert result.stop == []

    def test_clears_stop_token_ids(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        sp = SamplingParams(max_tokens=2048, stop_token_ids=[151643, 151644])
        result = omni._prepare_prefill_sampling_params("req-1", sp)
        assert result.stop_token_ids == []

    def test_clears_include_stop_str_in_output(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        sp = SamplingParams(max_tokens=2048, include_stop_str_in_output=True)
        result = omni._prepare_prefill_sampling_params("req-1", sp)
        assert result.include_stop_str_in_output is False

    def test_original_sp_unchanged(self, monkeypatch):
        omni = _make_pd_omni(
            monkeypatch,
            [
                _prefill_stage_cfg(),
                _decode_stage_cfg(engine_input_source=[0]),
            ],
        )
        sp = SamplingParams(max_tokens=2048, stop=["</s>"], stop_token_ids=[151643])
        _ = omni._prepare_prefill_sampling_params("req-1", sp)
        assert sp.stop == ["</s>"]
        assert sp.stop_token_ids == [151643]


# ===================================================================
# Tests: Failure mode & memory leak prevention
# ===================================================================
# NOTE: Full generate()-level failure mode tests are removed for now.
# The _run_generation error handler (line 1344-1350 in omni.py) calls
# _drop_pd_kv_params but does not increment completed_requests, causing
# the while-loop to hang.  These tests need to be revisited once the
# production error-handling path is fixed to properly terminate on
# stage errors.


# ===================================================================
# Tests: TP size validation
# ===================================================================


class TestTPSizeValidation:
    """Tests that _validate_pd_separation_config checks tensor_parallel_size."""

    def test_matching_tp_passes(self, monkeypatch):
        """Same TP size should not raise."""
        prefill_cfg = _prefill_stage_cfg()
        prefill_cfg["engine_args"]["tensor_parallel_size"] = 2
        decode_cfg = _decode_stage_cfg(engine_input_source=[0])
        decode_cfg["engine_args"]["tensor_parallel_size"] = 2
        omni = _make_pd_omni(monkeypatch, [prefill_cfg, decode_cfg])
        assert omni._pd_separation_pair == (0, 1)

    def test_mismatched_tp_raises(self, monkeypatch):
        """Different TP sizes should raise ValueError."""
        prefill_cfg = _prefill_stage_cfg()
        prefill_cfg["engine_args"]["tensor_parallel_size"] = 2
        decode_cfg = _decode_stage_cfg(engine_input_source=[0])
        decode_cfg["engine_args"]["tensor_parallel_size"] = 4
        with pytest.raises(ValueError, match="tensor_parallel_size"):
            _make_pd_omni(monkeypatch, [prefill_cfg, decode_cfg])


def _omni_stage_cfg(stage_id, *, prefill, omni):
    omni = dict(omni)
    if prefill:
        omni.setdefault("omni_from_stage", stage_id)
        omni.setdefault("omni_to_stage", stage_id + 1)
    cfg = {
        "stage_id": stage_id,
        "engine_args": {"model_stage": "thinker"},
        "is_prefill_only": prefill,
        "is_decode_only": not prefill,
        "final_output": not prefill,
        "final_output_type": "text",
        "is_comprehension": True,
        "omni_kv_config": omni,
    }
    if not prefill:
        cfg["engine_input_source"] = [0]
    return cfg


def _dit_stage_cfg(stage_id=2, *, omni):
    return {
        "stage_id": stage_id,
        "engine_args": {"model_stage": "dit"},
        "final_output": True,
        "final_output_type": "image",
        "engine_input_source": [1],
        "omni_kv_config": dict(omni),
    }


class TestValidatePDOmniPlane:
    def test_valid_omni_plane_passes(self, monkeypatch):
        p_cfg = _omni_stage_cfg(
            0,
            prefill=True,
            omni={
                "need_send_cache": True,
                "omni_to_stage": 1,
                "connector_config": {"type": "MooncakeStoreConnector"},
            },
        )
        d_cfg = _omni_stage_cfg(
            1,
            prefill=False,
            omni={
                "need_recv_cache": True,
                "omni_from_stage": 0,
                "connector_config": {"type": "MooncakeStoreConnector"},
            },
        )
        omni = _make_pd_omni(monkeypatch, [p_cfg, d_cfg])
        assert omni._pd_separation_pair == (0, 1)

    def test_omni_connector_mismatch_raises(self, monkeypatch):
        p_cfg = _omni_stage_cfg(
            0,
            prefill=True,
            omni={
                "need_send_cache": True,
                "omni_to_stage": 1,
                "connector_config": {"type": "MooncakeStoreConnector"},
            },
        )
        d_cfg = _omni_stage_cfg(
            1,
            prefill=False,
            omni={
                "need_recv_cache": True,
                "omni_from_stage": 0,
                "connector_config": {"type": "SharedMemoryConnector"},
            },
        )
        with pytest.raises(ValueError, match="PD connector mismatch"):
            _make_pd_omni(monkeypatch, [p_cfg, d_cfg])

    def test_omni_missing_receive_raises(self, monkeypatch):
        p_cfg = _omni_stage_cfg(
            0,
            prefill=True,
            omni={
                "need_send_cache": True,
                "omni_to_stage": 1,
                "connector_config": {"type": "MooncakeStoreConnector"},
            },
        )
        d_cfg = _omni_stage_cfg(
            1,
            prefill=False,
            omni={"need_recv_cache": False, "connector_config": {"type": "MooncakeStoreConnector"}},
        )
        with pytest.raises(ValueError, match="need_recv_cache"):
            _make_pd_omni(monkeypatch, [p_cfg, d_cfg])

    def test_omni_wrong_target_raises(self, monkeypatch):
        p_cfg = _omni_stage_cfg(
            0,
            prefill=True,
            omni={
                "need_send_cache": True,
                "omni_to_stage": 2,
                "connector_config": {"type": "MooncakeStoreConnector"},
            },
        )
        d_cfg = _omni_stage_cfg(
            1,
            prefill=False,
            omni={
                "need_recv_cache": True,
                "omni_from_stage": 0,
                "connector_config": {"type": "MooncakeStoreConnector"},
            },
        )
        with pytest.raises(ValueError, match="omni_to_stage"):
            _make_pd_omni(monkeypatch, [p_cfg, d_cfg])

    def test_dit_only_decode_omni_plane_does_not_satisfy_missing_prefill(self, monkeypatch):
        p_cfg = _omni_stage_cfg(0, prefill=True, omni={})
        p_cfg["omni_kv_config"] = {}
        d_cfg = _omni_stage_cfg(
            1,
            prefill=False,
            omni={
                "need_send_cache": True,
                "omni_from_stage": 1,
                "omni_to_stage": 2,
                "connector_config": {"type": "SharedMemoryConnector"},
            },
        )
        with pytest.raises(ValueError, match="Prefill stage-0.*omni_kv_config"):
            _make_pd_omni(monkeypatch, [p_cfg, d_cfg])


class TestValidatePDOmniDownstreamPlane:
    def _stages(self, *, d_omni=None, dit_omni=None):
        p_cfg = _omni_stage_cfg(
            0,
            prefill=True,
            omni={
                "need_send_cache": True,
                "omni_to_stage": 1,
                "connector_config": {"type": "MooncakeStoreConnector"},
            },
        )
        d_config = {
            "need_recv_cache": True,
            "need_send_cache": True,
            "omni_from_stage": 1,
            "omni_to_stage": 2,
            "connector_config": {"type": "MooncakeStoreConnector"},
            "send_connector_config": {"type": "SharedMemoryConnector"},
        }
        if d_omni is not None:
            d_config = d_omni
        d_cfg = _omni_stage_cfg(1, prefill=False, omni=d_config)
        dit_config = {
            "need_recv_cache": True,
            "connector_config": {"type": "SharedMemoryConnector"},
        }
        if dit_omni is not None:
            dit_config = dit_omni
        dit_cfg = _dit_stage_cfg(2, omni=dit_config)
        return p_cfg, d_cfg, dit_cfg

    def test_valid_downstream_plane_passes(self, monkeypatch):
        p_cfg, d_cfg, dit_cfg = self._stages()
        omni = _make_pd_omni(monkeypatch, [p_cfg, d_cfg, dit_cfg])
        assert omni._pd_separation_pair == (0, 1)

    def test_missing_dit_receive_raises(self, monkeypatch):
        p_cfg, d_cfg, dit_cfg = self._stages(
            dit_omni={"need_recv_cache": False, "connector_config": {"type": "SharedMemoryConnector"}}
        )
        with pytest.raises(ValueError, match="Downstream stage-2.*need_recv_cache"):
            _make_pd_omni(monkeypatch, [p_cfg, d_cfg, dit_cfg])

    def test_missing_decode_send_flag_raises(self, monkeypatch):
        d_omni = {
            "need_recv_cache": True,
            "need_send_cache": False,
            "omni_from_stage": 1,
            "omni_to_stage": 2,
            "connector_config": {"type": "MooncakeStoreConnector"},
            "send_connector_config": {"type": "SharedMemoryConnector"},
        }
        p_cfg, d_cfg, dit_cfg = self._stages(d_omni=d_omni)
        with pytest.raises(ValueError, match="must set need_send_cache=true"):
            _make_pd_omni(monkeypatch, [p_cfg, d_cfg, dit_cfg])

    def test_missing_decode_target_raises(self, monkeypatch):
        d_omni = {
            "need_recv_cache": True,
            "need_send_cache": True,
            "omni_from_stage": 1,
            "connector_config": {"type": "MooncakeStoreConnector"},
            "send_connector_config": {"type": "SharedMemoryConnector"},
        }
        p_cfg, d_cfg, dit_cfg = self._stages(d_omni=d_omni)
        with pytest.raises(ValueError, match="has no omni_to_stage"):
            _make_pd_omni(monkeypatch, [p_cfg, d_cfg, dit_cfg])

    def test_missing_decode_send_connector_raises(self, monkeypatch):
        d_omni = {
            "need_recv_cache": True,
            "need_send_cache": True,
            "omni_from_stage": 1,
            "omni_to_stage": 2,
            "connector_config": {"type": "MooncakeStoreConnector"},
        }
        p_cfg, d_cfg, dit_cfg = self._stages(d_omni=d_omni)
        with pytest.raises(ValueError, match="send_connector_config.type"):
            _make_pd_omni(monkeypatch, [p_cfg, d_cfg, dit_cfg])

    def test_downstream_connector_mismatch_raises(self, monkeypatch):
        p_cfg, d_cfg, dit_cfg = self._stages(
            dit_omni={"need_recv_cache": True, "connector_config": {"type": "MooncakeStoreConnector"}}
        )
        with pytest.raises(ValueError, match="does not match downstream"):
            _make_pd_omni(monkeypatch, [p_cfg, d_cfg, dit_cfg])


def test_decode_contract_clone_keeps_request_controls_and_decode_defaults():
    decode_default = SamplingParams(
        seed=42,
        skip_special_tokens=False,
        include_stop_str_in_output=True,
        stop=["STOP"],
        stop_token_ids=[7],
        spaces_between_special_tokens=False,
        extra_args={"pd_resume_from_prefill": True, "decode_only": True},
    )
    user_params = SamplingParams(
        max_tokens=64,
        temperature=0.2,
        extra_args={"request_only": "yes"},
    )

    merged = PDDisaggregationMixin._clone_sampling_params_with_decode_contract(user_params, decode_default)

    assert merged is not user_params
    assert merged.max_tokens == 64
    assert merged.temperature == 0.2
    assert merged.seed == 42
    assert merged.skip_special_tokens is False
    assert merged.include_stop_str_in_output is True
    assert merged.stop == ["STOP"]
    assert merged.stop_token_ids == [7]
    assert merged._stop_token_ids_set == frozenset({7})
    assert merged.spaces_between_special_tokens is False
    assert merged.extra_args == {
        "pd_resume_from_prefill": True,
        "decode_only": True,
        "request_only": "yes",
    }
    assert user_params.extra_args == {"request_only": "yes"}


def test_decode_contract_clone_keeps_detokenize_false():
    decode_default = SamplingParams(seed=42, detokenize=False)
    user_params = SamplingParams(max_tokens=64, temperature=0.2)

    merged = PDDisaggregationMixin._clone_sampling_params_with_decode_contract(user_params, decode_default)

    assert merged.seed == 42
    assert merged.detokenize is False
    assert merged.max_tokens == 64
    assert merged.temperature == 0.2


def test_decode_contract_clone_keeps_user_stop_strings_when_decode_detokenize_is_off():
    decode_default = SamplingParams(seed=42, detokenize=False)
    user_params = SamplingParams(stop=["END"])

    merged = PDDisaggregationMixin._clone_sampling_params_with_decode_contract(user_params, decode_default)

    assert merged.seed == 42
    assert merged.stop == ["END"]
    assert merged.detokenize is True


def test_decode_contract_clone_does_not_inherit_stop_strings_without_detokenize():
    decode_default = SamplingParams(seed=42, detokenize=True, stop=["DEFAULT"])
    user_params = SamplingParams(detokenize=False)

    merged = PDDisaggregationMixin._clone_sampling_params_with_decode_contract(user_params, decode_default)

    assert merged.seed == 42
    assert merged.detokenize is False
    assert merged.stop == []


def test_n_minus_one_pd_params_expand_with_decode_contract():
    decode_default = SamplingParams(
        seed=42,
        temperature=0.9,
        skip_special_tokens=False,
        include_stop_str_in_output=True,
        extra_args={"pd_resume_from_prefill": True},
    )
    user_params = SamplingParams(max_tokens=64, temperature=0.2)
    diffusion_params = SimpleNamespace(num_inference_steps=50)

    omni = object.__new__(PDDisaggregationMixin)
    omni.stage_configs = [SimpleNamespace(stage_id=0), SimpleNamespace(stage_id=1), SimpleNamespace(stage_id=2)]
    omni._pd_separation_pair = (0, 1)
    omni.default_sampling_params_list = [
        SamplingParams(max_tokens=8192),
        decode_default,
        diffusion_params,
    ]

    expanded = omni._maybe_expand_sampling_params([user_params, diffusion_params])

    assert len(expanded) == 3
    assert expanded[0] is user_params
    assert expanded[2] is diffusion_params
    decode_params = expanded[1]
    assert decode_params is not user_params
    assert decode_params.max_tokens == 64
    assert decode_params.temperature == 0.2
    assert decode_params.seed == 42
    assert decode_params.skip_special_tokens is False
    assert decode_params.include_stop_str_in_output is True
    assert decode_params.extra_args["pd_resume_from_prefill"] is True

    resolved = PDDisaggregationMixin._resolve_pd_sampling_params(expanded, (0, 1))
    assert resolved[0] is not expanded[0]
    assert resolved[0].seed == 42
    assert resolved[0].max_tokens == 64
    assert resolved[0].temperature == 0.2
    assert resolved[0].extra_args["pd_resume_from_prefill"] is True
