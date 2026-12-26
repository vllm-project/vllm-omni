# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""L1 CPU unit tests for Breeze-TTS-2 Ascend NPU enablement."""

from __future__ import annotations

import json
import subprocess
import sys
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from transformers import LlamaConfig, T5Gemma2TextConfig
from transformers.models.t5gemma2.modeling_t5gemma2 import T5Gemma2EncoderLayer, T5Gemma2TextEncoder
from vllm.config import CompilationMode, LoadConfig
from vllm.platforms import current_platform

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.distributed.omni_connectors.utils.initialization import load_omni_transfer_config
from vllm_omni.model_executor.models.breeze_tts_2.compile_utils import (
    maybe_compile_breeze,
    resolve_breeze_execution_settings,
)
from vllm_omni.model_executor.models.breeze_tts_2.depth_decoder import (
    BreezeDepthDecoder,
    BreezeDepthLayer,
    sample_graph_logits,
)
from vllm_omni.model_executor.models.breeze_tts_2.pipeline import BREEZE_TTS_2_PIPELINE
from vllm_omni.model_executor.models.breeze_tts_2.reference_encoder import BreezeReferenceEncoder
from vllm_omni.model_executor.models.breeze_tts_2.text_encoder_graph import (
    BreezeTextEncoderCompiled,
    BreezeTextEncoderGraph,
)
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Config,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_tiny_text_encoder() -> tuple[T5Gemma2TextEncoder, torch.nn.Linear]:
    config = T5Gemma2TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=16,
        layer_types=["full_attention"],
        dropout_rate=0.0,
    )
    config._attn_implementation = "sdpa"
    encoder = T5Gemma2TextEncoder(config).eval()
    projection = torch.nn.Linear(32, 48, bias=False).eval()
    return encoder, projection


def _make_tiny_depth_config() -> LlamaConfig:
    config = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=35,
        max_position_embeddings=16,
        rope_theta=500000.0,
        rope_scaling={
            "rope_type": "llama3",
            "factor": 32.0,
            "low_freq_factor": 0.001953125,
            "high_freq_factor": 0.0078125,
            "original_max_position_embeddings": 16,
        },
    )
    config.num_codebooks = 4
    config.audio_embed_size = 48
    return config


@pytest.mark.parametrize(
    ("inductor_behavior", "device_name"),
    [
        (False, "npu"),
        (NotImplementedError, None),
    ],
    ids=["npu-no-inductor", "unspecified-platform"],
)
def test_resolve_and_maybe_compile_breeze_falls_back_on_unsupported_platform(
    monkeypatch: pytest.MonkeyPatch,
    inductor_behavior: bool | type[NotImplementedError],
    device_name: str | None,
) -> None:
    if inductor_behavior is NotImplementedError:

        def _raise_not_impl() -> bool:
            raise NotImplementedError

        monkeypatch.setattr(current_omni_platform, "supports_torch_inductor", _raise_not_impl)
    else:
        monkeypatch.setattr(current_omni_platform, "supports_torch_inductor", lambda: bool(inductor_behavior))
    monkeypatch.setattr(current_omni_platform, "device_name", device_name, raising=False)
    monkeypatch.setattr(
        torch,
        "compile",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("torch.compile must not be called")),
    )

    def _dummy(x: torch.Tensor) -> torch.Tensor:
        return x

    enforce_eager, use_compile, reason = resolve_breeze_execution_settings()
    assert enforce_eager is False
    assert use_compile is False
    assert reason is not None
    assert "does not support torch.compile inductor" in reason
    assert maybe_compile_breeze(_dummy, component="depth_decoder.layer", use_compile=use_compile) is _dummy


def test_resolve_breeze_execution_settings_respects_enforce_eager_and_compilation_mode_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(current_omni_platform, "supports_torch_inductor", lambda: True)
    monkeypatch.setattr(
        torch,
        "compile",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("torch.compile must not be called")),
    )

    def _dummy(x: torch.Tensor) -> torch.Tensor:
        return x

    eager_cfg = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True))
    enforce_eager, use_compile, reason = resolve_breeze_execution_settings(eager_cfg)
    assert enforce_eager is True
    assert use_compile is False
    assert reason == "enforce_eager is enabled"
    assert maybe_compile_breeze(_dummy, component="reference_encoder", use_compile=use_compile) is _dummy

    none_mode_cfg = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
    )
    enforce_eager, use_compile, reason = resolve_breeze_execution_settings(none_mode_cfg)
    assert enforce_eager is False
    assert use_compile is False
    assert reason == "compilation_config.mode is NONE"
    assert maybe_compile_breeze(_dummy, component="depth_decoder.layer", use_compile=use_compile) is _dummy


def test_maybe_compile_breeze_delegates_to_torch_compile_when_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(current_omni_platform, "supports_torch_inductor", lambda: True)
    recorded: list[tuple[object, dict[str, object]]] = []

    def _sentinel(x: torch.Tensor) -> torch.Tensor:
        return x

    def _fake_compile(fn: object, **kwargs: object) -> object:
        recorded.append((fn, kwargs))
        return _sentinel

    monkeypatch.setattr(torch, "compile", _fake_compile)

    def _dummy(x: torch.Tensor) -> torch.Tensor:
        return x

    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=SimpleNamespace(mode=CompilationMode.VLLM_COMPILE),
    )
    enforce_eager, use_compile, reason = resolve_breeze_execution_settings(vllm_cfg)
    assert (enforce_eager, use_compile, reason) == (False, True, None)

    compiled = maybe_compile_breeze(
        _dummy,
        component="text_encoder",
        use_compile=use_compile,
        fullgraph=True,
        dynamic=True,
        options={"epilogue_fusion": False},
    )
    assert compiled is _sentinel
    assert recorded == [(_dummy, {"fullgraph": True, "dynamic": True, "options": {"epilogue_fusion": False}})]


@torch.inference_mode()
def test_breeze_components_run_eagerly_without_torch_compile_on_non_inductor_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(current_omni_platform, "supports_torch_inductor", lambda: False)
    monkeypatch.setattr(current_omni_platform, "device_name", "npu", raising=False)
    monkeypatch.setattr(
        current_omni_platform,
        "capture_graph",
        lambda *args, **kwargs: pytest.fail("unexpected graph setup"),
    )
    monkeypatch.setattr(
        current_omni_platform,
        "synchronize",
        lambda *args, **kwargs: pytest.fail("unexpected graph setup"),
    )
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(
        torch,
        "compile",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("torch.compile must not be called")),
    )

    encoder, projection = _make_tiny_text_encoder()
    text_compiled = BreezeTextEncoderCompiled(encoder, projection, use_compile=False)
    assert text_compiled._layer is T5Gemma2EncoderLayer.forward
    text_compiled.warmup(2)
    outputs = text_compiled.run_batch([torch.randint(0, 64, (5,), dtype=torch.long)])
    assert len(outputs) == 1
    assert outputs[0].shape == (5, 48)

    text_graph = BreezeTextEncoderGraph(encoder, projection, size=32, enforce_eager=True)
    assert text_graph.graph is None
    graph_outputs = text_graph.run_batch([torch.randint(0, 64, (5,), dtype=torch.long)])
    assert len(graph_outputs) == 1
    assert graph_outputs[0].shape == (5, 48)

    depth = BreezeDepthDecoder(_make_tiny_depth_config(), enforce_eager=True, use_compile=False).eval()
    torch.nn.init.normal_(depth.codebooks_head, std=0.1)
    hidden = torch.randn(1, 48)
    first = torch.tensor([3], dtype=torch.long)
    greedy_frames = depth.generate_frames(
        hidden,
        first,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        generators=[torch.Generator().manual_seed(42)],
    )
    assert depth._compiled_layer is BreezeDepthLayer.forward
    assert depth._compiled_sampler is sample_graph_logits
    assert depth._graphs[(1, 1, True)].graph is None
    assert greedy_frames.shape == (1, 4)

    sampled_frames = depth.generate_frames(
        hidden,
        first,
        temperature=0.9,
        top_k=50,
        top_p=1.0,
        generators=[torch.Generator().manual_seed(42)],
    )
    assert depth._graphs[(1, 1, False)].graph is None
    assert depth._graphs[(1, 1, False)].noise_generators is None
    assert sampled_frames.shape == (1, 4)
    assert torch.all((sampled_frames >= 0) & (sampled_frames < depth.vocab_size))

    codec_cfg = Qwen3TTSTokenizerV2Config(
        encoder_config=dict(
            hidden_size=16,
            num_filters=4,
            upsampling_ratios=[8, 6, 5, 4],
            num_residual_layers=1,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            intermediate_size=32,
            codebook_size=32,
            codebook_dim=8,
            vector_quantization_hidden_dimension=8,
            num_quantizers=4,
            upsample_groups=16,
        ),
        encoder_valid_num_quantizers=3,
    )
    monkeypatch.setattr(Qwen3TTSTokenizerV2Config, "from_pretrained", lambda *a, **kw: codec_cfg)
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(model="unused", revision=None, enforce_eager=True),
        load_config=LoadConfig(),
    )
    encode_calls = 0
    orig_encode_impl = BreezeReferenceEncoder._encode_impl

    def _counting_encode_impl(
        self: BreezeReferenceEncoder,
        waveform_frames: torch.Tensor,
        sample_lengths: torch.Tensor,
    ) -> torch.Tensor:
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode_impl(self, waveform_frames, sample_lengths)

    empty_cache_calls = 0

    def _counting_empty_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    monkeypatch.setattr(BreezeReferenceEncoder, "_encode_impl", _counting_encode_impl)
    monkeypatch.setattr(torch.accelerator, "empty_cache", _counting_empty_cache)
    ref_encoder = BreezeReferenceEncoder(vllm_cfg, use_compile=False)
    assert ref_encoder._compiled_encode == ref_encoder._encode_impl
    ref_encoder.warmup(1)
    assert encode_calls == 1
    assert empty_cache_calls == 1


def test_breeze_config_auto_registered_on_vllm_omni_import(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "model_type": "breeze",
                "architectures": ["BreezeForConditionalGeneration"],
            }
        ),
        encoding="utf-8",
    )
    code = "\n".join(
        [
            "import sys",
            "from pathlib import Path",
            "import vllm_omni",
            "from transformers import AutoConfig",
            "from vllm.transformers_utils.config import _CONFIG_REGISTRY",
            'assert type(AutoConfig.for_model("breeze")) is _CONFIG_REGISTRY["breeze"]',
            'assert "vllm_omni.model_executor.models.breeze_tts_2.modeling_breeze" not in sys.modules',
            'assert "vllm_omni.model_executor.models.breeze_tts_2.code2wav" not in sys.modules',
            "loaded = AutoConfig.from_pretrained(Path(sys.argv[1]))",
            'assert type(loaded) is _CONFIG_REGISTRY["breeze"]',
            'assert loaded.model_type == "breeze"',
            "import vllm_omni.model_executor.models.breeze_tts_2 as breeze_pkg",
            'assert breeze_pkg.BreezeCode2Wav.__name__ == "BreezeCode2Wav"',
            'assert breeze_pkg.BreezeForConditionalGeneration.__name__ == "BreezeForConditionalGeneration"',
            "try:",
            "    _ = breeze_pkg.DoesNotExist",
            "except AttributeError:",
            "    pass",
            "else:",
            '    raise AssertionError("expected AttributeError for unknown export")',
        ]
    )
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)


@pytest.mark.parametrize("profile", ["breeze_tts_2.yaml", "breeze_tts.yaml"])
def test_breeze_deploy_profiles_npu_override_enables_eager_and_clears_cuda_graphs(
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "npu", raising=False)

    deploy_path = get_deploy_config_path(profile)
    deploy = load_deploy_config(deploy_path)
    stages = merge_pipeline_deploy(BREEZE_TTS_2_PIPELINE, deploy)

    assert len(stages) == 2
    stage0 = stages[0].yaml_engine_args
    stage1 = stages[1].yaml_engine_args

    assert stage0["enforce_eager"] is True
    assert "compilation_config" not in stage0
    assert stage0["max_num_seqs"] == 2
    assert stage0["enable_prefix_caching"] is False
    assert stage0["enable_chunked_prefill"] is False
    assert stage0["async_scheduling"] is False
    assert stage0["kv_cache_memory_bytes"] == 536870912

    assert stage1["enforce_eager"] is True
    assert stage1["max_num_seqs"] == 2

    assert deploy.connectors is not None
    shm_extra = deploy.connectors["shm"]["extra"]
    assert shm_extra["decode_cudagraph_batch_sizes"] == []
    assert shm_extra["codec_streaming"] is True
    assert shm_extra["codec_chunk_ramp"] == [1, 2, 4, 5]

    transfer_cfg = load_omni_transfer_config(deploy_path)
    assert transfer_cfg is not None
    assert transfer_cfg.connectors[("0", "1")].extra["decode_cudagraph_batch_sizes"] == []


@pytest.mark.parametrize("profile", ["breeze_tts_2.yaml", "breeze_tts.yaml"])
def test_breeze_deploy_profiles_preserve_cuda_defaults(
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda", raising=False)

    deploy_path = get_deploy_config_path(profile)
    deploy = load_deploy_config(deploy_path)
    stages = merge_pipeline_deploy(BREEZE_TTS_2_PIPELINE, deploy)

    stage0 = stages[0].yaml_engine_args
    stage1 = stages[1].yaml_engine_args

    assert stage0["enforce_eager"] is False
    assert stage0["compilation_config"] == {
        "mode": 3,
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes": [1, 2, 32, 64, 128, 256],
    }
    assert stage1["enforce_eager"] is False

    assert deploy.connectors is not None
    assert deploy.connectors["shm"]["extra"]["decode_cudagraph_batch_sizes"] == [1, 2]

    transfer_cfg = load_omni_transfer_config(deploy_path)
    assert transfer_cfg is not None
    assert transfer_cfg.connectors[("0", "1")].extra["decode_cudagraph_batch_sizes"] == [1, 2]


@pytest.mark.parametrize(
    ("env_overrides", "expected_primary", "expected_escalation", "expected_queueing_seed"),
    [
        ({}, "small", "large-v3", 123),
        (
            {
                "BREEZE_TTS_2_TRANSCRIPT_MODEL": "openai/whisper-small",
                "BREEZE_TTS_2_TRANSCRIPT_ESCALATION_MODEL": "openai/whisper-large-v3",
                "BREEZE_TTS_2_QUEUEING_SEED": "124",
            },
            "openai/whisper-small",
            "openai/whisper-large-v3",
            124,
        ),
    ],
    ids=["default", "a3-overrides"],
)
def test_breeze_tts_2_transcript_model_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
    env_overrides: dict[str, str],
    expected_primary: str,
    expected_escalation: str,
    expected_queueing_seed: int,
) -> None:
    for var in (
        "BREEZE_TTS_2_TRANSCRIPT_MODEL",
        "BREEZE_TTS_2_TRANSCRIPT_ESCALATION_MODEL",
        "BREEZE_TTS_2_QUEUEING_SEED",
    ):
        if var in env_overrides:
            monkeypatch.setenv(var, env_overrides[var])
        else:
            monkeypatch.delenv(var, raising=False)

    module_path = Path(__file__).resolve().parents[3] / "tests/e2e/online_serving/test_breeze_tts_2.py"
    spec = spec_from_file_location("_test_breeze_tts_2_env_check", module_path)
    assert spec is not None and spec.loader is not None
    breeze_mod = module_from_spec(spec)
    spec.loader.exec_module(breeze_mod)

    captured_markers: list[tuple[str, ...]] = []
    wait_timeouts: list[float] = []
    overlap_wait_result = ["OmniCFGARScheduler concurrent logical requests: count=2"]

    class _Capture:
        def wait(self, timeout: float = 2.0) -> str:
            wait_timeouts.append(timeout)
            return overlap_wait_result[0]

    @contextmanager
    def _capture_stderr_evidence(markers):
        captured_markers.append(tuple(markers))
        yield _Capture()

    omni_server = SimpleNamespace(
        model="BreezeBlue/Breeze-TTS-2",
        host="127.0.0.1",
        port=8091,
        capture_stderr_evidence=_capture_stderr_evidence,
    )
    online_client = SimpleNamespace(send_audio_speech_request=MagicMock())
    monkeypatch.setattr(breeze_mod, "get_asset_path", lambda *args, **kwargs: "data:audio/wav;base64,AAAA")

    breeze_mod.test_english_streaming(omni_server, online_client, "advanced_model")
    streaming_payload = online_client.send_audio_speech_request.call_args.args[0]
    assert streaming_payload["transcript_model"] == expected_primary
    assert streaming_payload["transcript_escalation_model"] == expected_escalation
    assert streaming_payload["seed"] == 42

    breeze_mod.test_chinese_voice_design(omni_server, online_client, "advanced_model")
    chinese_payload = online_client.send_audio_speech_request.call_args.args[0]
    assert chinese_payload["transcript_model"] == expected_primary
    assert chinese_payload["transcript_escalation_model"] == expected_escalation
    assert chinese_payload["seed"] == 42

    breeze_mod.test_two_concurrent_requests(omni_server, online_client, "advanced_model")
    queue_payload = online_client.send_audio_speech_request.call_args.args[0]
    assert queue_payload["transcript_model"] == expected_primary
    assert queue_payload["seed"] == expected_queueing_seed
    assert "transcript_escalation_model" not in queue_payload

    breeze_mod.test_two_concurrent_plain_requests_overlap(omni_server, online_client, "advanced_model")
    overlap_payloads = online_client.send_audio_speech_request.call_args.args[0]
    assert isinstance(overlap_payloads, list) and len(overlap_payloads) == 2
    assert [payload["transcript_model"] for payload in overlap_payloads] == [expected_primary, expected_primary]
    assert [payload["seed"] for payload in overlap_payloads] == [42, 99]
    assert all("transcript_escalation_model" not in payload for payload in overlap_payloads)

    from vllm_omni.core.sched.omni_cfg_ar_scheduler import CONCURRENT_LOGICAL_REQUESTS_LOG_PREFIX

    assert breeze_mod._STAGE0_OVERLAP_MARKER == CONCURRENT_LOGICAL_REQUESTS_LOG_PREFIX
    assert breeze_mod._OVERLAP_LOG_ENV["VLLM_CONFIGURE_LOGGING"] == "1"
    logging_config = json.loads(
        Path(breeze_mod._OVERLAP_LOG_ENV["VLLM_LOGGING_CONFIG_PATH"]).read_text(encoding="utf-8")
    )
    scheduler_logger = logging_config["loggers"]["vllm_omni.core.sched.omni_cfg_ar_scheduler"]
    assert scheduler_logger["level"] == "DEBUG"
    overlap_handler = logging_config["handlers"][scheduler_logger["handlers"][0]]
    assert overlap_handler["stream"] == "ext://sys.stderr"
    assert overlap_handler["level"] == "DEBUG"
    assert captured_markers == [(breeze_mod._STAGE0_OVERLAP_MARKER,)]
    assert wait_timeouts == [5.0]

    overlap_wait_result[0] = ""
    with pytest.raises(AssertionError, match="OmniCFGARScheduler"):
        breeze_mod.test_two_concurrent_plain_requests_overlap(omni_server, online_client, "advanced_model")
    assert len(captured_markers) == 2

    breeze_mod.test_reference_cloning_and_direction(omni_server, online_client, "advanced_model", 1.0)
    clone_payload = online_client.send_audio_speech_request.call_args.args[0]
    assert clone_payload["transcript_model"] == expected_primary
    assert clone_payload["seed"] == 42
    assert "transcript_escalation_model" not in clone_payload
