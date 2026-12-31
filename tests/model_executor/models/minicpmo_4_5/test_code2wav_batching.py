# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import gc
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

import vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav as token2wav_module
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.graphs import (
    AttSlotPool,
    PromptBackedAttCache,
    SegmentedAttCache,
    StreamingAttCache,
    WholeEulerCFMGraphWrapper,
    WholeEulerExecutionArena,
    _materialize_att_rows,
    _pack_att_cache,
)
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import (
    BatchedToken2Wav,
    PromptFeatures,
    _token2wav_sdpa_context,
    plan_token2wav_encode_slices,
    relpos_encode_token_budget,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import (
    MiniCPMO45Code2Wav,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("profile", "startup", "expected"),
    [
        ("minicpmo_4_5_turn", True, 64),
        ("minicpmo_4_5_turn", False, 0),
        ("minicpmo_4_5", True, 0),
        ("sage_interaction_turn", True, 0),
        ("realtime_venus_omni_turn", True, 0),
        ("minicpmo_5_5", True, 0),
    ],
)
def test_cuda_turn_deployment_opt_ins(monkeypatch, profile, startup, expected):
    from tests.helpers.stage_config import get_deploy_config_path
    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
    from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config, merge_pipeline_deploy
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", "turn")
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    deploy = _apply_platform_overrides(load_deploy_config(get_deploy_config_path(f"{profile}.yaml")), platform="cuda")
    connector = deploy.connectors["connector_of_shared_memory"]
    assert connector["extra"].get("inline_tts_template", False) is (profile == "minicpmo_4_5_turn")
    pipeline = OMNI_PIPELINES[deploy.pipeline]
    resolved = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy)
    for stage in merge_pipeline_deploy(pipeline, deploy):
        enabled = profile in ("minicpmo_4_5", "minicpmo_4_5_turn") and stage.stage_id == 2
        assert stage.yaml_engine_args["supports_parallel_graph_warmup"] is enabled
        assert resolved.stage_by_id(stage.stage_id).model_config.supports_parallel_graph_warmup is enabled
    config = SimpleNamespace(
        model_config=resolved.stage_by_id(2).model_config, scheduler_config=SimpleNamespace(max_num_seqs=64)
    )
    model = SimpleNamespace(vllm_config=config, _startup_sweep_enabled=lambda: startup)
    assert MiniCPMO45Code2Wav._startup_batch_limit(model) == expected
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    assert MiniCPMO45Code2Wav._startup_batch_limit(model) == 0


def _upstream_att(att: object) -> object:
    """Hand the split K/V cache to upstream ``blocks_forward_chunk``.

    The fused body keeps ``att_cache`` as ``(depth, 2, N, H, T, D)`` so a layer
    slice is a contiguous K/V pair; upstream still reads ``[K | V]`` packed per
    layer. Production converts at the same boundary, so the eager stand-ins do
    too instead of asserting on the fused layout.
    """
    if isinstance(att, torch.Tensor) and att.ndim == 6:
        return _pack_att_cache(att)
    return att


def _eager_blocks_forward_chunk(
    estimator: nn.Module,
    inputs: torch.Tensor,
    time_embedding: torch.Tensor,
    mask: object,
    cnn_cache: object,
    att_cache: object,
    cnn_out: object,
    att_out: object,
) -> torch.Tensor:
    """Run upstream ``blocks_forward_chunk`` across the split K/V boundary.

    Upstream reads and writes ``[K | V]`` packed per layer, while the fused
    buffers keep ``(depth, 2, N, H, T, D)``. Pack the incoming cache, give
    upstream a packed shadow of the output buffer, then fold the result back
    into the K/V halves -- the same exchange the real wrapper performs.
    """
    packed_in = _upstream_att(att_cache)
    if isinstance(att_out, torch.Tensor) and att_out.ndim == 6:
        # ``(depth, 2, N, H, T, D)`` -> upstream's ``(depth, N, H, T, 2D)``.
        packed_out = att_out.new_zeros((att_out.shape[0],) + att_out.shape[2:5] + (att_out.shape[-1] * 2,))
        output = estimator.blocks_forward_chunk(inputs, time_embedding, mask, cnn_cache, packed_in, cnn_out, packed_out)
        key, value = packed_out.chunk(2, dim=-1)
        att_out[:, 0] = key
        att_out[:, 1] = value
        return output
    return estimator.blocks_forward_chunk(inputs, time_embedding, mask, cnn_cache, packed_in, cnn_out, att_out)


def test_npu_clone_oom_allows_lazy_whole_euler_capture():
    graph = SimpleNamespace(device=SimpleNamespace(type="npu"), enabled=True)
    x = Mock()
    x.clone.side_effect = torch.OutOfMemoryError("clone")

    def capture(features, *, setup_batch_limit, startup_batch_limit):
        assert setup_batch_limit == 4
        return WholeEulerCFMGraphWrapper._record(
            graph, (), SimpleNamespace(x=x), None, None, graph_batch=1, where="prompt"
        )

    backend = SimpleNamespace(
        _whole_euler_graph_wrapper=graph,
        precapture_hift=lambda: 0,
        prepare_prompt=lambda *args: object(),
        precapture_whole_euler=capture,
        precapture_flow_encoder=Mock(return_value=0),
        precapture_chunk_encoder=lambda features, *, setup_batch_limit: 0,
    )
    model = SimpleNamespace(
        backend=backend,
        _normalized_default_prompt=lambda: (None, "prompt"),
        _ref_setup_batch_size=4,
        _startup_batch_limit=lambda: 0,
    )
    MiniCPMO45Code2Wav._precapture_default_prompt(model)
    x.clone.assert_called_once()
    backend.precapture_flow_encoder.assert_called_once()
    assert graph.enabled and not getattr(graph, "_failed", False)


def test_encoder_precapture_failure_is_not_reported_as_lazy_fallback():
    graph = SimpleNamespace(_failed=False)

    def fail(features, *, setup_batch_limit):
        assert setup_batch_limit == 4
        graph._failed = True
        raise RuntimeError("encoder capture failed")

    backend = SimpleNamespace(
        _chunk_encoder_graph=graph,
        precapture_hift=lambda: 0,
        prepare_prompt=lambda *args: object(),
        precapture_whole_euler=lambda features, *, setup_batch_limit, startup_batch_limit: 0,
        precapture_flow_encoder=lambda features: 0,
        precapture_chunk_encoder=fail,
    )
    model = SimpleNamespace(
        backend=backend,
        _normalized_default_prompt=lambda: (None, "prompt"),
        _ref_setup_batch_size=4,
        _startup_batch_limit=lambda: 0,
    )
    with pytest.raises(RuntimeError, match="encoder capture failed"):
        MiniCPMO45Code2Wav._precapture_default_prompt(model)


class _FakeEncoder(nn.Module):
    encoders = ()

    def __init__(self):
        super().__init__()
        self.calls: list[int] = []
        self.last_chunk_calls: list[bool] = []

    def forward_chunk(self, xs, last_chunk=False, cnn_cache=None, att_cache=None):
        batch, length, _ = xs.shape
        self.calls.append(batch)
        self.last_chunk_calls.append(last_chunk)
        old_length = 0 if att_cache is None else att_cache.shape[3]
        output = xs[:, : max(1, length - 1)]
        cnn = xs[:, :1, :].transpose(1, 2).contiguous()
        marker = xs[:, 0, 0].reshape(1, batch, 1, 1, 1)
        att = marker.expand(1, batch, 1, old_length + output.shape[1], 1).clone()
        return output, cnn, att


class _FakeBlock:
    def __init__(self):
        conv1 = SimpleNamespace(causal_padding=(1, 0))
        self.conv = SimpleNamespace(
            in_channels=1,
            out_channels=1,
            block=[None, conv1],
        )
        self.attn = SimpleNamespace(num_heads=1, head_dim=1)


class _FakeEstimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = [_FakeBlock()]
        self.cfg_batches: list[int] = []
        self.speaker_order: list[list[float]] = []
        self.attention_cache_dtypes: list[torch.dtype | None] = []
        self.register_buffer("att_cache_buffer", torch.ones(1), persistent=False)
        self.register_buffer("cnn_cache_buffer", torch.ones(1), persistent=False)

    def t_embedder(self, time):
        return time[:, None]

    def blocks_forward_chunk(
        self,
        inputs,
        time,
        mask,
        cnn_cache,
        att_cache,
        cnn_out,
        att_out,
    ):
        del time, mask, cnn_cache
        self.attention_cache_dtypes.append(att_cache.dtype if isinstance(att_cache, torch.Tensor) else None)
        self.cfg_batches.append(inputs.shape[0])
        self.speaker_order.append(inputs[:, 2, 0].tolist())
        marker = inputs[:, 1, 0]
        cnn_out.copy_(marker.reshape(1, -1, 1, 1).expand_as(cnn_out))
        att_out.copy_(marker.reshape(1, -1, 1, 1, 1).expand_as(att_out))
        return inputs[:, 1:2]


class _FakeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.estimator = _FakeEstimator()
        self.inference_cfg_rate = 0.7
        self.register_buffer("rand_noise", torch.zeros(1, 1, 100), persistent=False)


class _FakeFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _FakeEncoder()
        self.encoder_proj = nn.Identity()
        self.decoder = _FakeDecoder()
        self.spk_embed_affine_layer = nn.Identity()

    def input_embedding(self, tokens):
        return tokens.to(torch.float32).unsqueeze(-1)


class _FakeHiFT(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls: list[int] = []

    def forward(self, batch, device):
        mel = batch["speech_feat"].transpose(1, 2).to(device)
        return self.inference(mel, mel.new_zeros((mel.shape[0], 1, 0)))

    def inference(self, mel, source):
        del source
        self.calls.append(mel.shape[0])
        speech = mel[:, 0].repeat_interleave(3, dim=1)
        generated_source = speech[:, None]
        return speech, generated_source


class _FakeToken2Wav:
    cold_setups: list[tuple[str, str]]

    def __init__(self):
        self.flow = _FakeFlow()
        self.hift = _FakeHiFT()
        self.float16 = False
        self.n_timesteps = 2
        self.mel_cache_len = 1
        self.source_cache_len = 2
        self.speech_window = torch.hamming_window(4, periodic=False)
        self.prompt_calls = 0

    def _prepare_prompt(self, prompt_wav):
        del prompt_wav
        self.prompt_calls += 1
        return (
            torch.tensor([[5, 6]], dtype=torch.long),
            torch.tensor([2], dtype=torch.int32),
            torch.ones(1, 1),
            torch.ones(1, 4, 1),
            torch.tensor([4], dtype=torch.int32),
        )

    def stream(self, *args, **kwargs):
        raise AssertionError("sequential stream fallback must never be called")

    def __call__(self, *args, **kwargs):
        raise AssertionError("sequential __call__ fallback must never be called")


def _config(minimum: int = 1, initial: int = 0, *, runtime_prompt_cache_size: int = 4, setup_cache_size: int = 1):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model="/fake/model",
            stage_connector_config={
                "extra": {
                    "code2wav_min_batch_size": minimum,
                    "code2wav_initial_batch_size": initial,
                    "token2wav_runtime_prompt_cache_size": runtime_prompt_cache_size,
                    "token2wav_setup_cache_size": setup_cache_size,
                    "prompt_cache_id": "shared",
                    "prompt_wav": "/fake/prompt.wav",
                }
            },
        )
    )


@pytest.mark.parametrize(
    ("replica_id", "enabled", "expected"),
    [("0", True, False), ("1", False, False), ("1", None, False), ("1", True, True)],
)
def test_code2wav_tight_memory_is_configured_per_secondary_replica(monkeypatch, replica_id, enabled, expected):
    from tests.helpers.stage_config import get_deploy_config_path
    from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", replica_id)
    deploy = load_deploy_config(get_deploy_config_path("minicpmo_4_5_2device.yaml"))
    resolved = _apply_platform_overrides(deploy, platform="npu")
    extra = dict(resolved.connectors["connector_of_shared_memory"]["extra"])
    if enabled is None:
        extra.pop("secondary_vocoder_tight_memory", None)
        monkeypatch.setenv("MINICPMO_CODE2WAV_SECONDARY_TIGHT_MEMORY", "1")
    elif not enabled:
        extra["secondary_vocoder_tight_memory"] = False
    config = _config()
    config.model_config.stage_connector_config["extra"].update(extra)
    model = MiniCPMO45Code2Wav(vllm_config=config)
    extra = model._extra_config()
    assert extra["token2wav_setup_cache_size"] == (2 if expected else 64)
    assert extra["token2wav_setup_host_cache_size"] == (64 if expected else 512)
    assert extra["micro_batch_size"] == (4 if expected else 8)
    assert model._chunk_encoder_graph_config["padded_flow_history"] > 0
    assert model._chunk_encoder_graph_config["padded_flow_continuations"] is (replica_id == "0")
    assert model._cfm_graph_config["att_copy_max_bytes"] == (64 * 2**20 if expected else 0)
    assert model._cfm_graph_config["segmented_att_copy_max_bytes"] == (64 * 2**20 if expected else 0)


@pytest.mark.parametrize(("npu", "limit", "expected"), [(True, 0, 0), (True, 2**24, 2**24), (False, 2**24, 0)])
def test_code2wav_attention_copy_limit(monkeypatch, npu, limit, expected):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: npu)
    monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", "1")
    config = _config()
    config.model_config.stage_connector_config["extra"].update(
        secondary_vocoder_tight_memory=True, cfm_attention_copy_max_bytes=limit
    )
    graph = MiniCPMO45Code2Wav(vllm_config=config)._cfm_graph_config
    assert graph["att_copy_max_bytes"] == graph["segmented_att_copy_max_bytes"] == expected


@pytest.mark.parametrize(
    ("cuda", "extra", "env", "expected"),
    [
        (True, {}, None, True),
        (False, {}, None, False),
        (True, {"cfm_fused_body": False}, None, False),
        (True, {"token2wav_allow_tf32": False}, None, False),
        (True, {"code2wav_allow_tf32": False}, None, False),
        (True, {}, "off", False),
        (True, {"token2wav_allow_tf32": False}, "tf32", True),
        (True, {"cfm_fused_body": True, "token2wav_allow_tf32": False}, None, True),
    ],
)
def test_cfm_fused_body_default_respects_platform_and_precision(monkeypatch, cuda, extra, env, expected):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: cuda)
    monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    monkeypatch.delenv("MINICPMO_CODE2WAV_TF32", raising=False)
    if env is not None:
        monkeypatch.setenv("MINICPMO_CODE2WAV_TF32", env)
    config = _config()
    config.model_config.stage_connector_config["extra"].update(extra)

    model = MiniCPMO45Code2Wav(vllm_config=config)

    assert model._cfm_graph_config["fused_body"] is expected
    assert model._cfm_graph_config["slot_pool"] is False
    assert model._cfm_graph_config["row_offset_merge"] is False


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ({}, False),
        ({"token2wav_float16": True}, True),
        ({"cfm_float16": True}, True),
        ({"cfm_fused_body": True}, True),
        ({"cfm_fused_body": False, "token2wav_float16": True}, False),
    ],
)
def test_cfm_fused_body_defaults_on_for_rocm_fp16(monkeypatch, extra, expected):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setenv("MINICPMO_CODE2WAV_TF32", "off")
    config = _config()
    config.model_config.stage_connector_config["extra"].update(extra)

    model = MiniCPMO45Code2Wav(vllm_config=config)

    assert model._cfm_graph_config["fused_body"] is expected


@pytest.mark.parametrize("extra,expected", [({}, True), ({"cfm_fused_body": False}, False)])
def test_cfm_fused_body_defaults_on_for_npu(monkeypatch, extra, expected):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)
    monkeypatch.delenv("MINICPMO_CODE2WAV_TF32", raising=False)
    # NPU fusion does not use TF32, so the TF32 opt-out must not disable it.
    monkeypatch.setenv("MINICPMO_CODE2WAV_TF32", "off")
    config = _config()
    config.model_config.stage_connector_config["extra"].update(extra)

    model = MiniCPMO45Code2Wav(vllm_config=config)

    assert model._cfm_graph_config["fused_body"] is expected


@pytest.mark.parametrize(
    ("extra", "max_num_seqs", "micro"),
    [
        ({}, 6, 6),
        ({}, 64, 16),
        ({"micro_batch_size": 2}, 6, 2),
        ({"max_graph_batch": 8}, 64, 8),
    ],
)
def test_whole_euler_micro_batch_defaults_to_stage_concurrency(extra, max_num_seqs, micro):
    config = _config()
    config.model_config.stage_connector_config["extra"].update(extra)
    config.scheduler_config = SimpleNamespace(max_num_seqs=max_num_seqs)

    model = MiniCPMO45Code2Wav(vllm_config=config)

    assert model._cfm_graph_config["micro_batch_size"] == micro
    if "max_graph_batch" in extra:
        assert model._cfm_graph_config["max_graph_batch"] == extra["max_graph_batch"]


@pytest.mark.parametrize("rows,expected", [(16, list(range(1, 9))), ([1, 3, 8, 16], [1, 3, 8])])
def test_encoder_capture_batches_are_exact_and_capped_by_stage_concurrency(rows, expected):
    config = _config()
    config.scheduler_config = SimpleNamespace(max_num_seqs=8)
    config.model_config.stage_connector_config["extra"].update(
        enable_code2wav_encoder_graph=True, code2wav_encoder_graph_rows=rows
    )
    model = MiniCPMO45Code2Wav(vllm_config=config)
    assert model._chunk_encoder_graph_config["rows"] == expected
    backend = BatchedToken2Wav(_FakeToken2Wav(), chunk_encoder_graph_config=model._chunk_encoder_graph_config)
    assert backend._chunk_encoder_graph.rows == tuple(expected)


@pytest.mark.parametrize("rows", [0, -1, [], [0, 1]])
def test_encoder_capture_batches_reject_invalid_configuration(rows):
    config = _config()
    config.model_config.stage_connector_config["extra"]["code2wav_encoder_graph_rows"] = rows
    with pytest.raises(ValueError, match="code2wav_encoder_graph_rows"):
        MiniCPMO45Code2Wav(vllm_config=config)


@pytest.mark.parametrize("chunk_enabled,flow_enabled", [(False, True), (True, False), (True, True)])
def test_encoder_graph_configs_remain_independent(monkeypatch, chunk_enabled, flow_enabled):
    config = _config()
    config.scheduler_config = SimpleNamespace(max_num_seqs=3)
    config.model_config.stage_connector_config["extra"].update(
        enable_code2wav_encoder_graph=chunk_enabled,
        code2wav_encoder_max_graphs=2,
        code2wav_encoder_capture_after=4,
        cfm_encoder_cuda_graph=flow_enabled,
        cfm_encoder_graph_rows=[1, 2, 4],
        micro_batch_size=2,
    )
    model = MiniCPMO45Code2Wav(vllm_config=config)
    flow_config = model._encoder_graph_config
    chunk_config = model._chunk_encoder_graph_config
    assert flow_config["enabled"] is flow_enabled
    assert flow_config["rows"] == [1, 2]
    sentinel = object()
    seen = []

    def build(self, options, connector):
        seen.append(options)
        return sentinel if options["enabled"] else None

    monkeypatch.setattr(BatchedToken2Wav, "_build_encoder_graphs", build)
    backend = BatchedToken2Wav(
        _FakeToken2Wav(), encoder_graph_config=flow_config, chunk_encoder_graph_config=chunk_config
    )
    assert seen == [flow_config]
    assert backend._encoder_graphs is (sentinel if flow_enabled else None)
    assert (backend._chunk_encoder_graph is not None) is chunk_enabled
    if chunk_enabled:
        assert backend._chunk_encoder_graph.max_graphs == 2
        assert backend._chunk_encoder_graph.capture_after == 4


def _model(initial: int = 0, minimum: int = 1, *, runtime_prompt_cache_size: int = 4, setup_cache_size: int = 1):
    token2wav = _FakeToken2Wav()
    backend = BatchedToken2Wav(token2wav, setup_cache_size=setup_cache_size)
    _enable_fake_ragged_kernel(backend)
    model = MiniCPMO45Code2Wav(
        vllm_config=_config(
            minimum=minimum,
            initial=initial,
            runtime_prompt_cache_size=runtime_prompt_cache_size,
            setup_cache_size=setup_cache_size,
        )
    )
    model.backend = backend
    return model, token2wav


def test_setup_cache_reuses_read_only_state_for_the_same_exact_batch():
    token2wav = _FakeToken2Wav()
    adapter = BatchedToken2Wav(token2wav, setup_cache_size=2)
    prompt = adapter.prepare_prompt("shared", "/fake/prompt.wav")

    first = adapter.setup_batch(prompt, 1)
    encoder_calls = list(token2wav.flow.encoder.calls)
    snapshots = {name: tensor.clone() for name, tensor in {**first[0].flow_cache, **first[0].hift_cache}.items()}
    second = adapter.setup_batch(prompt, 1)

    assert first is not second
    assert first[0] is second[0]
    assert token2wav.flow.encoder.calls == encoder_calls

    adapter.decode_batch(
        torch.tensor([[10, 11]]),
        prompt,
        second,
        last_chunk=False,
    )
    for name, expected in snapshots.items():
        cache = first[0].flow_cache if name in first[0].flow_cache else first[0].hift_cache
        torch.testing.assert_close(cache[name], expected)


def test_setup_solves_the_prompt_once_for_every_batch_size():
    token2wav = _FakeToken2Wav()
    adapter = BatchedToken2Wav(token2wav, setup_cache_size=1)
    prompt = adapter.prepare_prompt("shared", "/fake/prompt.wav")

    single = adapter.setup_batch(prompt, 1)
    pair = adapter.setup_batch(prompt, 2)

    assert token2wav.flow.encoder.calls == [1]
    assert pair == [single[0], single[0]]
    assert list(adapter._setup_cache) == [(prompt.cache_key, 0)]


def test_setup_cache_evicts_least_recent_prompt():
    token2wav = _FakeToken2Wav()
    adapter = BatchedToken2Wav(token2wav, setup_cache_size=1)
    first = adapter.prepare_prompt("first", "/fake/first.wav")
    second = adapter.prepare_prompt("second", "/fake/second.wav")

    adapter.setup_batch(first, 1)
    adapter.setup_batch(second, 2)
    adapter.setup_batch(first, 1)

    assert token2wav.flow.encoder.calls == [1, 1, 1]
    assert list(adapter._setup_cache) == [(first.cache_key, 0)]


def test_setup_without_cache_still_solves_one_shared_row():
    token2wav = _FakeToken2Wav()
    adapter = BatchedToken2Wav(token2wav, setup_cache_size=0)
    prompt = adapter.prepare_prompt("shared", "/fake/prompt.wav")

    states = adapter.setup_batch(prompt, 3)

    assert token2wav.flow.encoder.calls == [1]
    assert states[0] is states[1] is states[2]
    assert not adapter._setup_cache


def test_has_cached_setup_probes_the_setup_batch_key_read_only():
    token2wav = _FakeToken2Wav()
    adapter = BatchedToken2Wav(token2wav, setup_cache_size=1)
    first = adapter.prepare_prompt("first", "/fake/first.wav")
    second = adapter.prepare_prompt("second", "/fake/second.wav")

    assert not adapter.has_cached_setup(first)
    adapter.setup_batch(first, 1)
    assert adapter.has_cached_setup(first)
    assert not adapter.has_cached_setup(second)
    assert token2wav.flow.encoder.calls == [1]

    adapter.setup_batch(second, 1)
    assert not adapter.has_cached_setup(first)
    assert adapter.has_cached_setup(second)


def test_evict_prompt_clears_features_and_setup_state():
    token2wav = _FakeToken2Wav()
    adapter = BatchedToken2Wav(token2wav, setup_cache_size=2)
    first = adapter.prepare_prompt("first", "/fake/first.wav")
    adapter.setup_batch(first, 1)

    adapter.evict_prompt("first", "/fake/first.wav")
    assert ("first", "/fake/first.wav") not in adapter._prompt_features
    assert all(key[0] != first.cache_key for key in adapter._setup_cache)


def _enable_fake_ragged_kernel(adapter: BatchedToken2Wav) -> None:
    """Keep fake-model tests focused on ragged grouping and row mapping."""
    estimator = adapter.flow.decoder.estimator
    estimator.in_proj = nn.Identity()

    def fake_ragged_kernel(
        estimator,
        estimator_input,
        time_embedding,
        attn_mask,
        cnn_cache,
        att_cache,
        cnn_cache_buffer,
        att_cache_buffer,
        valid_lengths,
    ):
        del valid_lengths
        return estimator.blocks_forward_chunk(
            estimator_input,
            time_embedding,
            attn_mask,
            cnn_cache,
            _upstream_att(att_cache),
            cnn_cache_buffer,
            att_cache_buffer,
        )

    adapter._blocks_forward_chunk_ragged = fake_ragged_kernel  # type: ignore[method-assign]


def _info(
    request_id: str,
    chunk_seq: int,
    codes: list[int],
    *,
    last_chunk: bool = False,
    cache_epoch: int = 0,
):
    return {
        "codes": {"audio": torch.tensor(codes, dtype=torch.long)},
        "meta": {
            "request_id": request_id,
            "chunk_seq": chunk_seq,
            "cache_epoch": cache_epoch,
            "last_chunk": last_chunk,
            "prompt_cache_id": "shared",
        },
    }


def _forward(model, infos, placeholder_counts=None, request_ids=None):
    placeholder_counts = placeholder_counts or [1] * len(infos)
    input_ids = torch.zeros(sum(placeholder_counts), dtype=torch.long)
    return model(
        input_ids=input_ids,
        seq_token_counts=placeholder_counts,
        runtime_additional_information=infos,
        request_ids=request_ids,
    )


def _runtime_ref_info(request_id: str, reference: torch.Tensor):
    info = _info(request_id, 0, [10, 11])
    info["codes"]["ref"] = reference
    info["meta"]["ref_audio_sr"] = 16000
    info["meta"].pop("prompt_cache_id")
    return info


def test_runtime_prompt_cache_rejects_negative_capacity():
    with pytest.raises(ValueError, match="runtime prompt cache capacity must be >= 0"):
        _model(runtime_prompt_cache_size=-1)


@pytest.mark.parametrize("capacity", [0, 4])
@pytest.mark.parametrize("initial_codes", [[], [10, 11]])
def test_runtime_prompt_reuse_preserves_output_without_caching_setup(capacity, initial_codes):
    model, token2wav = _model(runtime_prompt_cache_size=capacity, setup_cache_size=0)
    reference = torch.tensor([0.0, 0.25, -0.25, 0.0])

    def request(request_id):
        info = _runtime_ref_info(request_id, reference)
        info["codes"]["audio"] = torch.tensor(initial_codes, dtype=torch.long)
        if not initial_codes:
            info["meta"].update(code_flat_numel=0, tts_is_last_chunk=True, turn_end=False)
        return info

    first = _forward(model, [request("voice-a")], request_ids=["internal-a"])
    key = model._request_prompt_keys["internal-a"]
    prompt = model._runtime_prompts[key]
    features = model.backend._prompt_features[(prompt.cache_id, prompt.path)]
    feature_snapshots = [value.clone() for value in (features.speech_tokens, features.speaker_embedding, features.mels)]
    first_state = model._states["internal-a"].token2wav
    model.on_requests_finished(["internal-a"])
    assert not model._states
    assert not model._request_prompt_keys
    assert Path(prompt.path).is_file() == bool(capacity)
    assert (key in model._runtime_prompts) == bool(capacity)
    if capacity:
        assert prompt.owners == set()

    second = _forward(model, [request("voice-b")], request_ids=["internal-b"])
    second_state = model._states["internal-b"].token2wav
    assert token2wav.prompt_calls == (1 if capacity else 2)
    # Every request still runs setup; only immutable reference extraction is reused.
    assert token2wav.flow.encoder.calls == [1] * (4 if initial_codes else 2)
    torch.testing.assert_close(
        first.multimodal_outputs["model_outputs"][0],
        second.multimodal_outputs["model_outputs"][0],
        rtol=0,
        atol=0,
    )
    for old_cache, new_cache in (
        (first_state.flow_cache, second_state.flow_cache),
        (first_state.hift_cache, second_state.hift_cache),
    ):
        for name, value in new_cache.items():
            torch.testing.assert_close(value, old_cache[name], rtol=0, atol=0)
            if value.numel():
                assert value.data_ptr() != old_cache[name].data_ptr()
    for actual, expected in zip(
        (features.speech_tokens, features.speaker_embedding, features.mels), feature_snapshots, strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    model.on_requests_finished(["internal-b"])
    assert not model._states
    assert not model._request_prompt_keys
    assert bool(model.backend._prompt_features) == bool(capacity)


def test_runtime_prompt_cache_evicts_only_unowned_references():
    model, _ = _model(runtime_prompt_cache_size=1)
    _forward(model, [_runtime_ref_info("a", torch.tensor([0.0, 0.1]))])
    first_key = model._request_prompt_keys["a"]
    first = model._runtime_prompts[first_key]
    _forward(model, [_runtime_ref_info("b", torch.tensor([0.0, 0.2]))])
    second_key = model._request_prompt_keys["b"]
    second = model._runtime_prompts[second_key]
    assert set(model._runtime_prompts) == {first_key, second_key}
    assert first.owners == {"a"}
    assert second.owners == {"b"}
    assert Path(first.path).is_file() and Path(second.path).is_file()

    model.on_requests_finished(["a"])
    assert list(model._runtime_prompts) == [second_key]
    assert not Path(first.path).exists()
    assert (first.cache_id, first.path) not in model.backend._prompt_features
    assert Path(second.path).is_file()
    assert set(model._states) == {"b"}
    assert model._request_prompt_keys == {"b": second_key}
    model.on_requests_finished(["b"])
    assert list(model._runtime_prompts) == [second_key]
    assert second.owners == set()
    assert not model._states
    assert not model._request_prompt_keys


def test_runtime_prompt_cache_refreshes_lru_order():
    model, token2wav = _model(runtime_prompt_cache_size=2)
    keys, paths = {}, {}
    for index, voice in enumerate((1, 2, 1, 3)):
        request_id = str(index)
        _forward(model, [_runtime_ref_info(request_id, torch.tensor([0.0, voice / 10]))])
        key = model._request_prompt_keys[request_id]
        keys[voice] = key
        paths[voice] = Path(model._runtime_prompts[key].path)
        model.on_requests_finished([request_id])
    assert token2wav.prompt_calls == 3
    assert list(model._runtime_prompts) == [keys[1], keys[3]]
    assert not paths[2].exists()
    assert paths[1].is_file() and paths[3].is_file()
    assert len(model.backend._prompt_features) == 2


def test_runtime_prompt_zero_capacity_preserves_same_batch_reference_swap():
    model, token2wav = _model(runtime_prompt_cache_size=0)
    reference_a = torch.tensor([0.0, 0.1])
    reference_b = torch.tensor([0.0, 0.2])
    request_ids = ["internal-a", "internal-b"]
    _forward(
        model,
        [_runtime_ref_info("voice-a", reference_a), _runtime_ref_info("voice-b", reference_b)],
        request_ids=request_ids,
    )
    key_a, key_b = (model._request_prompt_keys[request_id] for request_id in request_ids)
    prompts = {key: model._runtime_prompts[key] for key in (key_a, key_b)}
    features = {key: model.backend._prompt_features[(prompt.cache_id, prompt.path)] for key, prompt in prompts.items()}

    # Both old owners must transfer before capacity-zero eviction can run:
    # releasing A first would otherwise delete the reference needed by B.
    swapped = [_runtime_ref_info("voice-a", reference_b), _runtime_ref_info("voice-b", reference_a)]
    for info in swapped:
        info["meta"]["cache_epoch"] = 1
    _forward(model, swapped, request_ids=request_ids)

    expected_keys = {"internal-a": key_b, "internal-b": key_a}
    assert model._request_prompt_keys == expected_keys
    assert set(model._runtime_prompts) == {key_a, key_b}
    assert token2wav.prompt_calls == 2
    for request_id, key in expected_keys.items():
        prompt = prompts[key]
        assert model._runtime_prompts[key] is prompt
        assert prompt.owners == {request_id}
        assert Path(prompt.path).is_file()
        assert model.backend._prompt_features[(prompt.cache_id, prompt.path)] is features[key]
        state = model._states[request_id]
        assert (state.cache_epoch, state.chunk_seq) == (1, 0)
        assert (state.prompt_cache_id, state.prompt_wav) == (prompt.cache_id, prompt.path)

    model.on_requests_finished(request_ids)
    assert not model._states
    assert not model._request_prompt_keys
    assert not model._runtime_prompts
    assert not model.backend._prompt_features
    assert all(not Path(prompt.path).exists() for prompt in prompts.values())


def test_runtime_prompt_cache_removes_retained_wavs_on_model_destruction(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    model, _ = _model()
    _forward(model, [_runtime_ref_info("a", torch.tensor([0.0, 0.1]))])
    key = model._request_prompt_keys["a"]
    path = Path(model._runtime_prompts[key].path)
    model.on_requests_finished(["a"])
    assert path.is_file()
    del model
    gc.collect()
    assert not path.exists()
    assert not path.parent.exists()


def test_adapter_runs_true_batch_cfg_and_splits_request_caches():
    token2wav = _FakeToken2Wav()
    adapter = BatchedToken2Wav(token2wav)
    prompt = adapter.prepare_prompt("shared", "/fake/prompt.wav")
    states = adapter.setup_batch(prompt, 2)
    audios, states = adapter.decode_batch(
        torch.tensor([[10, 11], [20, 21]]),
        prompt,
        states,
        last_chunk=False,
    )

    assert token2wav.prompt_calls == 1
    # Setup solves the shared prompt once; the chunk runs both requests together.
    assert token2wav.flow.encoder.calls == [1, 2]
    assert token2wav.flow.decoder.estimator.cfg_batches == [2, 2, 4, 4]
    speaker_order = token2wav.flow.decoder.estimator.speaker_order
    assert all(order == [1.0, 0.0] for order in speaker_order[:2])
    assert all(order == [1.0, 1.0, 0.0, 0.0] for order in speaker_order[2:])
    assert token2wav.hift.calls == [2]
    assert len(audios) == 2
    cache0 = states[0].flow_cache["estimator_cnn_cache"]
    cache1 = states[1].flow_cache["estimator_cnn_cache"]
    assert cache0.data_ptr() != cache1.data_ptr()
    assert cache0[0, 0, 0, 0, 0].item() == 10
    assert cache1[0, 0, 0, 0, 0].item() == 20


@pytest.mark.parametrize("different_lengths", [False, True])
@pytest.mark.parametrize("ragged_device", [None, "cuda", "npu"])
def test_cross_reference_batch_matches_independent_streams(different_lengths, ragged_device):
    """Different voices share a solve without sharing conditioning or history."""
    batch = 8

    def prepare_prompt(path):
        voice = int(Path(path).stem.split("-")[-1])
        length = 2 + voice % 3 if different_lengths else 2
        return (
            torch.arange(5, 5 + length).unsqueeze(0),
            torch.tensor([length], dtype=torch.int32),
            torch.tensor([[1.0 if voice % 2 == 0 else -1.0]]),
            torch.full((1, length + 2, 1), float(voice + 1)),
            torch.tensor([length + 2], dtype=torch.int32),
        )

    def make_model():
        model, token2wav = _model()
        token2wav._prepare_prompt = prepare_prompt
        token2wav.flow.decoder.rand_noise = torch.zeros(1, 1, 1024)
        return model, token2wav

    model, token2wav = make_model()
    independent = [make_model()[0] for _ in range(batch)]
    replays = []
    if ragged_device is not None:
        # Exercise dispatch on CPU; real CUDA replay/parity is tested separately.
        def replay(**kwargs):
            replays.append(kwargs["prompt_lengths"])
            return None

        model.backend._whole_euler_graph_wrapper = SimpleNamespace(
            enabled=True, device=SimpleNamespace(type=ragged_device), ragged_body=object(), replay=replay
        )
    merged = ragged_device == "cuda"
    for chunk in range(8):
        infos = []
        for row in range(batch):
            info = _info(f"voice-{row}", chunk, list(range(10 + row, 30 + row)), last_chunk=chunk == 7)
            info["meta"].update(prompt_cache_id=f"voice-{row}", prompt_wav=f"/fake/voice-{row}.wav")
            infos.append(info)
        result = _forward(model, infos)
        # Only CUDA ragged Whole-Euler opts into cross-reference batching.
        expected_batch = batch if merged else 1
        assert token2wav.flow.decoder.estimator.cfg_batches[-2:] == [2 * expected_batch] * 2
        expected_speakers = (
            [1.0 if row % 2 == 0 else -1.0 for row in range(batch)] + [0.0] * batch if merged else [-1.0, 0.0]
        )
        assert token2wav.flow.decoder.estimator.speaker_order[-1] == expected_speakers
        assert token2wav.hift.calls[-1] == expected_batch
        if merged:
            assert replays[-1] == [4 + row % 3 if different_lengths else 4 for row in range(batch)]
        for row, (single, info) in enumerate(zip(independent, infos, strict=True)):
            expected = _forward(single, [info])
            torch.testing.assert_close(
                result.multimodal_outputs["model_outputs"][row], expected.multimodal_outputs["model_outputs"][0]
            )
            if chunk == 7:
                continue
            state = model._states[f"voice-{row}"].token2wav
            reference = single._states[f"voice-{row}"].token2wav
            for name, cache in reference.flow_cache.items():
                torch.testing.assert_close(state.flow_cache[name], cache)
            for name, cache in reference.hift_cache.items():
                torch.testing.assert_close(state.hift_cache[name], cache)
        if chunk:
            caches = [state.token2wav.flow_cache["estimator_att_cache"] for state in model._states.values()]
            assert len({cache.data_ptr() for cache in caches}) == len(caches)
    assert not model._states


@pytest.mark.parametrize("backend_kind", ["step_graph", "trt"])
@pytest.mark.parametrize("different_references", [False, True])
@pytest.mark.parametrize("mixed_histories", [False, True])
def test_mixed_requests_preserve_configured_cfm_backend(backend_kind, different_references, mixed_histories):
    model, _ = _model()
    independent = [_model()[0] for _ in range(2)]

    def info(row, chunk):
        result = _info(f"request-{row}", chunk, [10 + row, 20 + row, 30 + row])
        voice = row if different_references else 0
        result["meta"].update(prompt_cache_id=f"voice-{voice}", prompt_wav=f"/fake/voice-{voice}.wav")
        return result

    # Mixed references and mixed cache ages must preserve the configured backend.
    initial_chunks = [2, 1] if mixed_histories else [1, 1]
    for row, count in enumerate(initial_chunks):
        for chunk in range(count):
            _forward(model, [info(row, chunk)])
            _forward(independent[row], [info(row, chunk)])
    adapter = model.backend
    calls = []

    if backend_kind == "step_graph":

        def replay(inputs, time, cnn, att, cnn_out, att_out, mask=None):
            calls.append("step_graph")
            out = adapter.flow.decoder.estimator.blocks_forward_chunk(
                inputs, time, mask, cnn, _upstream_att(att), cnn_out, att_out
            )
            return out, cnn_out, att_out

        adapter._cfm_graph_wrapper = SimpleNamespace(enabled=True, replay=replay)
    else:

        def step(*, x, mu, t, spks, cond, cnn_cache, att_cache):
            calls.append("trt")
            stepper, adapter._trt_stepper = adapter._trt_stepper, None
            try:
                return adapter._estimator_step(
                    adapter.flow.decoder.estimator,
                    x=x,
                    mu=mu,
                    time=t,
                    speakers=spks,
                    cond=cond,
                    cnn_cache=cnn_cache,
                    att_cache=att_cache,
                )
            finally:
                adapter._trt_stepper = stepper

        adapter._trt_stepper = SimpleNamespace(step=step)

    for chunk in range(3):
        calls.clear()
        infos = [info(row, chunk + count) for row, count in enumerate(initial_chunks)]
        result = _forward(model, infos)
        groups = 2 if different_references or mixed_histories else 1
        assert calls == [backend_kind] * (groups * adapter.n_timesteps)
        for row in range(2):
            expected = _forward(independent[row], [infos[row]])
            torch.testing.assert_close(
                result.multimodal_outputs["model_outputs"][row], expected.multimodal_outputs["model_outputs"][0]
            )


def test_relpos_encode_token_budget_leaves_room_for_upsample_and_cache():
    # The NPU crash was 6968 vs 985: 3333 tokens * 2 + cache overflowed max_pos=5000.
    assert relpos_encode_token_budget(max_pos=5000, stride=2, cache_offset=150, lookahead=3) <= 1024
    assert relpos_encode_token_budget(max_pos=5000, stride=2, cache_offset=150, lookahead=3, cap=3000) == 2346
    assert plan_token2wav_encode_slices(3333, max_frames=1024, min_nonfinal=4, last_chunk=True) == [
        (0, 1024),
        (1024, 2048),
        (2048, 3072),
        (3072, 3333),
    ]
    assert plan_token2wav_encode_slices(50, max_frames=40, min_nonfinal=20, last_chunk=False) == [
        (0, 30),
        (30, 50),
    ]


def test_decode_batch_splits_overlong_prefill_inside_relpos_budget():
    token2wav = _FakeToken2Wav()
    adapter = BatchedToken2Wav(token2wav)
    prompt = adapter.prepare_prompt("shared", "/fake/prompt.wav")
    states = adapter.setup_batch(prompt, 1)
    setup_encodes = len(token2wav.flow.encoder.calls)
    adapter._max_encode_token_frames = lambda _states: 4

    audios, _ = adapter.decode_batch(
        torch.arange(10, dtype=torch.long).reshape(1, -1),
        prompt,
        states,
        last_chunk=True,
    )

    assert token2wav.flow.encoder.calls[setup_encodes:] == [1, 1, 1]
    assert token2wav.flow.encoder.last_chunk_calls[setup_encodes:] == [False, False, True]
    assert len(audios) == 1
    assert audios[0].numel() > 0


def test_ragged_overlong_prefill_uses_relpos_safe_exact_slices():
    token2wav = _FakeToken2Wav()
    token2wav.flow.encoder.pre_lookahead_layer = SimpleNamespace(pre_lookahead_len=3)
    adapter = BatchedToken2Wav(token2wav)
    _enable_fake_ragged_kernel(adapter)
    prompt = adapter.prepare_prompt("shared", "/fake/prompt.wav")
    states = adapter.setup_batch(prompt, 2)
    setup_encodes = len(token2wav.flow.encoder.calls)
    adapter._max_encode_token_frames = lambda _states: 4

    tokens = [
        torch.arange(10, dtype=torch.long),
        torch.arange(4, dtype=torch.long),
    ]
    last_chunks = [True, False]
    audios, next_states = adapter.decode_ragged_batch(
        tokens,
        prompt,
        states,
        last_chunks=last_chunks,
    )

    assert token2wav.flow.encoder.calls[setup_encodes:] == [1, 1, 1, 1]
    assert token2wav.flow.encoder.last_chunk_calls[setup_encodes:] == [False, False, True, False]
    assert len(audios) == len(next_states) == 2
    assert all(audio.numel() > 0 for audio in audios)

    for row, (row_tokens, last_chunk) in enumerate(zip(tokens, last_chunks, strict=True)):
        reference_token2wav = _FakeToken2Wav()
        reference_token2wav.flow.encoder.pre_lookahead_layer = SimpleNamespace(pre_lookahead_len=3)
        reference_adapter = BatchedToken2Wav(reference_token2wav)
        reference_prompt = reference_adapter.prepare_prompt("shared", "/fake/prompt.wav")
        reference_states = reference_adapter.setup_batch(reference_prompt, 1)
        reference_adapter._max_encode_token_frames = lambda _states: 4
        reference_audio, reference_state = reference_adapter.decode_batch(
            row_tokens.unsqueeze(0),
            reference_prompt,
            reference_states,
            last_chunk=last_chunk,
        )
        torch.testing.assert_close(audios[row], reference_audio[0])
        for cache_name, expected in reference_state[0].flow_cache.items():
            torch.testing.assert_close(
                next_states[row].flow_cache[cache_name],
                expected,
            )
        for cache_name, expected in reference_state[0].hift_cache.items():
            torch.testing.assert_close(
                next_states[row].hift_cache[cache_name],
                expected,
            )


def test_ragged_diffusion_batches_eight_rows_and_preserves_exact_results():
    token2wav = _FakeToken2Wav()
    adapter = BatchedToken2Wav(token2wav)
    _enable_fake_ragged_kernel(adapter)
    prompt = adapter.prepare_prompt("shared", "/fake/prompt.wav")
    states = adapter.setup_batch(prompt, 8)
    token2wav.flow.encoder.calls.clear()
    token2wav.flow.decoder.estimator.cfg_batches.clear()
    token2wav.hift.calls.clear()
    tokens = [
        *(torch.tensor([10 + row, 11 + row, 12 + row]) for row in range(6)),
        torch.tensor([20, 21]),
        torch.tensor([30, 31]),
    ]
    last_chunks = [False] * 6 + [True, True]

    audios, next_states = adapter.decode_ragged_batch(
        tokens,
        prompt,
        states,
        last_chunks=last_chunks,
    )

    assert token2wav.flow.encoder.calls == [6, 2]
    assert token2wav.flow.decoder.estimator.cfg_batches == [16, 16]
    assert token2wav.hift.calls == [6, 2]
    assert len(audios) == len(next_states) == 8

    for row, (row_tokens, last_chunk) in enumerate(zip(tokens, last_chunks, strict=True)):
        reference_adapter = BatchedToken2Wav(_FakeToken2Wav())
        reference_prompt = reference_adapter.prepare_prompt("shared", "/fake/prompt.wav")
        reference_states = reference_adapter.setup_batch(reference_prompt, 1)
        reference_audio, reference_state = reference_adapter.decode_batch(
            row_tokens.unsqueeze(0),
            reference_prompt,
            reference_states,
            last_chunk=last_chunk,
        )
        torch.testing.assert_close(audios[row], reference_audio[0])
        for cache_name, expected in reference_state[0].flow_cache.items():
            torch.testing.assert_close(
                next_states[row].flow_cache[cache_name],
                expected,
            )
        for cache_name, expected in reference_state[0].hift_cache.items():
            torch.testing.assert_close(
                next_states[row].hift_cache[cache_name],
                expected,
            )


def test_npu_patch_preserves_ragged_estimator_contract():
    script = r"""
import sys

import torch

# Model import and NPU patching must work without loading vocoder assets.
core_module = "vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav"
sys.modules[core_module] = None
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav

from tests.model_executor.models.minicpmo_4_5.test_code2wav_batching import (
    _FakeToken2Wav,
    _enable_fake_ragged_kernel,
)
import vllm_omni.platforms.npu.models.minicpmo_4_5_code2wav as npu_patch


class _FailGraphRunner:
    def run(self, *args, **kwargs):
        raise AssertionError("ragged decode must bypass the exact-shape NPU Graph")


npu_patch.apply_minicpmo_4_5_code2wav_patch()
del sys.modules[core_module]
adapter = BatchedToken2Wav(_FakeToken2Wav())
_enable_fake_ragged_kernel(adapter)
prompt = adapter.prepare_prompt("shared", "/fake/prompt.wav")
states = adapter.setup_batch(prompt, 2)
npu_patch._backend_graph_runners[adapter] = _FailGraphRunner()
audios, next_states = adapter.decode_ragged_batch(
    [
        torch.tensor([10, 11, 12]),
        torch.tensor([20, 21]),
    ],
    prompt,
    states,
    last_chunks=[False, True],
)
assert len(audios) == len(next_states) == 2
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def test_decode_cfm_enters_platform_sdpa_context(monkeypatch):
    entered: list[str] = []

    @contextmanager
    def recording_context():
        entered.append("enter")
        yield
        entered.append("exit")

    monkeypatch.setattr(
        token2wav_module,
        "_token2wav_sdpa_context",
        lambda _device: recording_context(),
    )
    adapter = BatchedToken2Wav(_FakeToken2Wav())
    _enable_fake_ragged_kernel(adapter)
    adapter._decode_cfm(
        torch.ones((2, 1, 2)),
        torch.ones((2, 1)),
        torch.zeros((2, 1, 2)),
        cnn_cache=None,
        att_cache=None,
        valid_lengths=[2, 1],
    )

    assert entered == ["enter", "exit"]


def test_eager_cfm_reads_the_step_sizes_to_the_host_once(monkeypatch):
    """The eager Euler loop must not sync the stream for ``dt`` on every decode."""
    adapter = BatchedToken2Wav(_FakeToken2Wav())
    reads: list[str] = []

    def recording(name):
        original = getattr(torch.Tensor, name)

        def read(self, *args, **kwargs):
            # The fake estimator records its inputs with ``tolist``; skip those.
            if sys._getframe(1).f_code.co_filename != __file__:
                reads.append(name)
            return original(self, *args, **kwargs)

        return read

    for name in ("item", "tolist"):
        monkeypatch.setattr(torch.Tensor, name, recording(name))

    def decode():
        adapter._decode_cfm(
            torch.ones((1, 1, 2)),
            torch.ones((1, 1)),
            torch.zeros((1, 1, 2)),
            cnn_cache=None,
            att_cache=None,
        )

    decode()
    assert reads == ["tolist"]
    decode()
    assert reads == ["tolist"]


def test_ragged_decode_bypasses_exact_shape_accelerators():
    adapter = BatchedToken2Wav(_FakeToken2Wav())
    _enable_fake_ragged_kernel(adapter)

    class ForbiddenAccelerator:
        def replay(self, *args):
            pytest.fail("ragged decode must not use the exact-shape CFM graph")

        def step(self, **kwargs):
            pytest.fail("ragged decode must not use the exact-shape TensorRT stepper")

    accelerator = ForbiddenAccelerator()
    adapter._cfm_graph_wrapper = accelerator
    adapter._trt_stepper = accelerator
    adapter._decode_cfm(
        torch.ones((2, 1, 2)),
        torch.ones((2, 1)),
        torch.zeros((2, 1, 2)),
        cnn_cache=None,
        att_cache=None,
        valid_lengths=[2, 1],
    )


def test_ragged_decode_fails_when_estimator_has_no_ragged_kernel():
    adapter = BatchedToken2Wav(_FakeToken2Wav())

    with pytest.raises(
        RuntimeError,
        match=r'"reason":"ragged_kernel_unavailable"',
    ):
        adapter._decode_cfm(
            torch.ones((2, 1, 2)),
            torch.ones((2, 1)),
            torch.zeros((2, 1, 2)),
            cnn_cache=None,
            att_cache=None,
            valid_lengths=[2, 1],
        )


def test_cfm_graph_receives_bfloat16_cache_in_compute_dtype():
    adapter = BatchedToken2Wav(_FakeToken2Wav(), bfloat16_attention_cache=True)
    seen_dtypes: list[torch.dtype] = []

    class RecordingGraph:
        def replay(self, estimator_input, time_embedding, cnn_cache, att_cache, cnn_out, att_out, attn_mask=None):
            del time_embedding, cnn_cache
            seen_dtypes.append(att_cache.dtype)
            return estimator_input[:, :1], cnn_out, att_out

    adapter._cfm_graph_wrapper = RecordingGraph()
    adapter._estimator_step(
        adapter.flow.decoder.estimator,
        x=torch.ones((2, 1, 2)),
        mu=torch.ones((2, 1, 2)),
        time=torch.zeros(2),
        speakers=torch.ones((2, 1)),
        cond=torch.zeros((2, 1, 2)),
        cnn_cache=torch.zeros((1, 2, 2, 1)),
        att_cache=torch.zeros((1, 2, 2, 1, 2, 1), dtype=torch.bfloat16),
    )

    assert seen_dtypes == [torch.float32]


def test_estimator_step_bridges_the_split_cache_into_the_single_step_graph():
    """The single-step graph wrapper must see upstream packed ``[K | V]`` caches, both entry modes.

    The wrapper's graph_fn is upstream ``blocks_forward_chunk``, which walks the
    layers on packed caches: the split input cache must be packed on the way in
    and the packed output folded back into the split buffer on the way out --
    the same exchange the eager branch and the Whole-Euler bridge perform.
    """
    adapter = BatchedToken2Wav(_FakeToken2Wav())
    estimator = adapter.flow.decoder.estimator
    seen: list[tuple[torch.Tensor, torch.Tensor]] = []

    class RecordingGraph:
        def replay(self, estimator_input, time_embedding, cnn_cache, att_cache, cnn_out, att_out, attn_mask=None):
            del time_embedding, cnn_cache, attn_mask
            seen.append((att_cache, att_out))
            # Mark the packed output halves apart, so the fold-back into the
            # split buffer is proven direction by direction.
            width = att_out.shape[-1] // 2
            att_out[..., :width] = 1.0
            att_out[..., width:] = -1.0
            cnn_out.fill_(0.0)
            return estimator_input[:, :1], cnn_out, att_out

    adapter._cfm_graph_wrapper = RecordingGraph()
    kwargs = dict(
        x=torch.ones((2, 1, 2)),
        mu=torch.ones((2, 1, 2)),
        time=torch.zeros(2),
        speakers=torch.ones((2, 1)),
        cond=torch.zeros((2, 1, 2)),
    )

    # Cold start: no history, so the wrapper gets a packed 0-frame cache and
    # the split buffer comes back filled from the packed output.
    _, _, cold_att = adapter._estimator_step(estimator, cnn_cache=None, att_cache=None, **kwargs)
    cold_in, cold_out = seen[-1]
    assert cold_in.ndim == 5 and int(cold_in.shape[-2]) == 0
    assert cold_out.ndim == 5 and int(cold_out.shape[-1]) == 2 * int(cold_att.shape[-1])
    assert cold_att.ndim == 6 and int(cold_att.shape[1]) == 2
    assert torch.equal(cold_att[:, 0], torch.ones_like(cold_att[:, 0]))
    assert torch.equal(cold_att[:, 1], -torch.ones_like(cold_att[:, 1]))

    # Continuation: the split 6-D cache is handed over packed, and the split
    # buffer returns refilled.
    att_cache = torch.arange(12, dtype=torch.float32).reshape(1, 2, 2, 1, 3, 1)
    _, _, cont_att = adapter._estimator_step(estimator, cnn_cache=None, att_cache=att_cache, **kwargs)
    cont_in, cont_out = seen[-1]
    assert cont_in.ndim == 5
    assert torch.equal(cont_in, torch.cat((att_cache[:, 0], att_cache[:, 1]), dim=-1))
    assert cont_out.shape[-1] == 2 * int(cont_att.shape[-1])
    assert cont_att.shape == (1, 2, 2, 1, 5, 1)
    assert torch.equal(cont_att[:, 0], torch.ones_like(cont_att[:, 0]))
    assert torch.equal(cont_att[:, 1], -torch.ones_like(cont_att[:, 1]))


def test_att_slot_pool_round_trips_the_split_kv_layout():
    """Adoption and materialization must agree on the split K/V slot layout.

    The pool mirrors the arena layout -- ``(n_t, depth, 2, 2 * slots, heads,
    frames, head_dim)`` with one request's CFG pair on rows ``2 * slot`` and
    ``2 * slot + 1``, the rows ``_replay_slots``' host index table selects for
    the graph -- and this walks the bookkeeping exchange that table drives:
    adopt a request's split cache into the slot's rows and materialize the
    logical cache back out. The graph-driven half of ``_replay_slots`` (mask
    scatter, in-place write, trim) runs only on a captured graph and has no
    CPU-side test; what the host side must agree on -- the row pair and its
    CFG order, the free-frame scatter order, the adoption round-trip, and
    materialization of a reordered layout -- is asserted here.
    """
    adapter = BatchedToken2Wav(_FakeToken2Wav())
    arena = WholeEulerExecutionArena(adapter.flow.decoder.estimator, device=torch.device("cpu"), dtype=torch.float32)
    n_t, depth, heads, head_dim, suffix = (
        arena.n_timesteps,
        arena.depth,
        arena.heads,
        arena.head_dim,
        2,
    )
    pool = AttSlotPool(arena, slots=2, frames=8, suffix=suffix)
    assert pool.rows().shape == (n_t, depth, 2, 4, heads, 8, head_dim)

    # A request's cache after a chunk: streaming frames, then the suffix.
    streaming = 3
    frames = suffix + streaming
    cache = torch.arange(n_t * depth * 2 * 2 * heads * frames * head_dim, dtype=torch.float32).reshape(
        n_t, depth, 2, 2, heads, frames, head_dim
    )
    handle = pool.adopt(cache)
    assert handle is not None
    assert handle.shape == (n_t, depth, 2, 2, heads, frames, head_dim)
    assert 0 <= 2 * handle.slot and 2 * handle.slot + 1 < 2 * pool.slots

    # Adoption round-trips: materializing the handle returns the input.
    assert torch.equal(handle.materialize(), cache)

    # The physical slot holds the suffix frames first, then the streaming
    # frames, in the order adopt() scatters them, and each CFG half of the
    # request lands on its own row of the pair the replay table selects.
    slot = pool.storage[:, :, :, 2 * handle.slot : 2 * handle.slot + 2]
    for half, row in enumerate((2 * handle.slot, 2 * handle.slot + 1)):
        pool_row = pool.storage[:, :, :, row]
        cache_half = cache[:, :, :, half]
        assert torch.equal(pool_row[..., :suffix, :], cache_half[..., streaming:, :])
        assert torch.equal(pool_row[..., suffix : suffix + streaming, :], cache_half[..., :streaming, :])

    # Materialization follows a reordered layout: ``layout`` lists the
    # streaming frames' physical order and the suffix frames follow it. The
    # expected physical order is spelled out here rather than read back from
    # ``physical_frames()``, which is the same view ``materialize()``
    # consumes -- an ordering regression there must fail this assert, not
    # agree with itself.
    handle.layout = [4, 2, 3]
    expected = torch.stack([slot[..., index, :] for index in [4, 2, 3, *range(suffix)]], dim=5)
    assert torch.equal(handle.materialize(), expected)

    # A cache on any other layout fails loudly instead of aliasing wrong axes.
    with pytest.raises(ValueError):
        pool.adopt(torch.zeros(n_t, depth, 2, 2, heads, frames + 2 * head_dim))


def test_npu_sdpa_context_uses_platform_patch(monkeypatch):
    entered: list[str] = []

    @contextmanager
    def recording_context():
        entered.append("enter")
        yield
        entered.append("exit")

    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.platforms.npu.models.step_audio2_token2wav",
        SimpleNamespace(npu_token2wav_sdpa_context=recording_context),
    )
    with _token2wav_sdpa_context(SimpleNamespace(type="npu")):
        assert entered == ["enter"]

    assert entered == ["enter", "exit"]


def test_ragged_outputs_fail_closed_on_middle_hole():
    adapter = BatchedToken2Wav(_FakeToken2Wav())
    prompt = adapter.prepare_prompt("shared", "/fake/prompt.wav")
    states = adapter.setup_batch(prompt, 3)
    audios: list[torch.Tensor | None] = [
        torch.zeros(1),
        None,
        torch.ones(1),
    ]
    next_states = [states[0], None, states[2]]

    with pytest.raises(
        RuntimeError,
        match=r'"reason":"incomplete_ragged_output","audio_rows":\[1\],"state_rows":\[1\]',
    ):
        adapter._require_complete_ragged_outputs(audios, next_states)


@pytest.mark.parametrize(
    "bfloat16_attention_cache",
    [False, True],
    ids=["fp32-cache", "bf16-cache"],
)
def test_ragged_dit_two_step_decode_matches_per_row_exact_decode(
    bfloat16_attention_cache: bool,
):
    from cosyvoice2.flow.decoder_dit import DiT

    torch.manual_seed(17)
    template = DiT(
        in_channels=4,
        out_channels=1,
        depth=2,
        num_heads=2,
        head_dim=2,
        hidden_size=4,
    ).eval()
    template_state = {name: value.detach().clone() for name, value in template.state_dict().items()}
    rand_noise = torch.randn(1, 1, 32)

    def make_adapter() -> BatchedToken2Wav:
        token2wav = _FakeToken2Wav()
        estimator = DiT(
            in_channels=4,
            out_channels=1,
            depth=2,
            num_heads=2,
            head_dim=2,
            hidden_size=4,
        ).eval()
        estimator.load_state_dict(template_state)
        token2wav.flow.decoder.estimator = estimator
        token2wav.flow.decoder.rand_noise = rand_noise.clone()
        return BatchedToken2Wav(
            token2wav,
            bfloat16_attention_cache=bfloat16_attention_cache,
        )

    ragged_adapter = make_adapter()
    ragged_prompt = ragged_adapter.prepare_prompt("shared", "/fake/prompt.wav")
    ragged_states = ragged_adapter.setup_batch(ragged_prompt, 2)

    exact_adapters = [make_adapter(), make_adapter()]
    exact_prompts = [adapter.prepare_prompt("shared", "/fake/prompt.wav") for adapter in exact_adapters]
    exact_states = [
        adapter.setup_batch(prompt, 1) for adapter, prompt in zip(exact_adapters, exact_prompts, strict=True)
    ]
    tolerance = (2e-2, 2e-3) if bfloat16_attention_cache else (1e-5, 1e-6)
    steps = [
        (
            [torch.tensor([10, 11, 12]), torch.tensor([20, 21, 22])],
            [False, True],
        ),
        (
            [torch.tensor([13, 14]), torch.tensor([22, 23, 24])],
            [True, True],
        ),
    ]
    first_step_history_width: int | None = None

    for step, (tokens, last_chunks) in enumerate(steps):
        if step == 1:
            assert first_step_history_width is not None
            assert all(
                int(state.flow_cache["estimator_att_cache"].shape[-2]) == first_step_history_width
                for state in ragged_states
            )
        ragged_audios, ragged_states = ragged_adapter.decode_ragged_batch(
            tokens,
            ragged_prompt,
            ragged_states,
            last_chunks=last_chunks,
        )
        for row, (adapter, prompt) in enumerate(zip(exact_adapters, exact_prompts, strict=True)):
            exact_audios, exact_states[row] = adapter.decode_batch(
                tokens[row].unsqueeze(0),
                prompt,
                exact_states[row],
                last_chunk=last_chunks[row],
            )
            torch.testing.assert_close(
                ragged_audios[row],
                exact_audios[0],
                rtol=tolerance[0],
                atol=tolerance[1],
            )
            for cache_name, expected in exact_states[row][0].flow_cache.items():
                actual = ragged_states[row].flow_cache[cache_name]
                assert actual.dtype == expected.dtype
                torch.testing.assert_close(
                    actual,
                    expected,
                    rtol=tolerance[0],
                    atol=tolerance[1],
                )
            for cache_name, expected in exact_states[row][0].hift_cache.items():
                torch.testing.assert_close(
                    ragged_states[row].hift_cache[cache_name],
                    expected,
                    rtol=tolerance[0],
                    atol=tolerance[1],
                )

        estimator_att = ragged_states[0].flow_cache["estimator_att_cache"]
        assert estimator_att.shape[-2] > 0
        if step == 0:
            first_step_history_width = int(estimator_att.shape[-2])
        else:
            assert first_step_history_width is not None
            assert int(estimator_att.shape[-2]) > first_step_history_width


def test_fade_in_out_limits_overlap_to_available_previous_audio():
    speech = torch.arange(6, dtype=torch.float32).reshape(1, -1)
    previous = torch.full((1, 3), 2.0)
    window = torch.hamming_window(8, periodic=False)

    actual = BatchedToken2Wav._fade_in_out(speech, previous, window)

    expected = torch.arange(6, dtype=torch.float32).reshape(1, -1)
    expected[..., :3] = expected[..., :3] * window[:3] + previous * window[-3:]
    torch.testing.assert_close(actual, expected)
    assert actual.data_ptr() == speech.data_ptr()


def test_fade_in_out_without_previous_audio_preserves_input_storage():
    speech = torch.arange(6, dtype=torch.float32).reshape(1, -1)
    previous = torch.empty((1, 0), dtype=torch.float32)
    window = torch.hamming_window(8, periodic=False)

    actual = BatchedToken2Wav._fade_in_out(speech, previous, window)

    torch.testing.assert_close(actual, speech)
    assert actual.data_ptr() == speech.data_ptr()


def test_estimator_cache_stack_split_round_trip_preserves_cfg_rows():
    token2wav = _FakeToken2Wav()
    adapter = BatchedToken2Wav(token2wav)
    prompt = adapter.prepare_prompt("shared", "/fake/prompt.wav")
    states = adapter.setup_batch(prompt, 2)
    _, states = adapter.decode_batch(
        torch.tensor([[10, 11], [20, 21]]),
        prompt,
        states,
        last_chunk=False,
    )

    stacked = adapter._stack_flow_cache(states)
    stacked["estimator_att_cache"] = adapter._stack_estimator_att(
        [state.flow_cache["estimator_att_cache"] for state in states]
    )
    assert stacked["estimator_cnn_cache"].shape[2] == 4
    # ``(n_t, depth, 2, rows, heads, frames, head_dim)``: the K/V halves keep
    # their own axis and the two CFG rows of each request land on the row axis.
    assert stacked["estimator_att_cache"].shape[2] == 2
    assert stacked["estimator_att_cache"].shape[3] == 4
    restored = adapter._split_flow_cache(stacked, 2)
    for original, round_tripped in zip(states, restored, strict=True):
        torch.testing.assert_close(
            round_tripped["estimator_cnn_cache"],
            original.flow_cache["estimator_cnn_cache"],
        )
        torch.testing.assert_close(
            round_tripped["estimator_att_cache"],
            original.flow_cache["estimator_att_cache"],
        )


@pytest.mark.parametrize("attention_dtype", [torch.float32, torch.bfloat16])
def test_split_flow_cache_trims_each_request_like_the_batch_trim(attention_dtype):
    """Trimming per request while splitting equals trimming the stacked batch first."""
    adapter = BatchedToken2Wav(_FakeToken2Wav(), bfloat16_attention_cache=attention_dtype == torch.bfloat16)
    batch_size, prompt_len, frames = 3, 5, 12
    torch.manual_seed(0)
    stacked = {
        "conformer_cnn_cache": torch.randn(batch_size, 2, 3),
        "conformer_att_cache": torch.randn(2, batch_size, 2, 4, 6),
        "estimator_cnn_cache": torch.randn(4, 2, 2 * batch_size, 3, 2),
        "estimator_att_cache": torch.randn(4, 2, 2, 2 * batch_size, 2, frames, 6),
    }

    restored = adapter._split_flow_cache(stacked, batch_size, estimator_att_keep=(prompt_len, 4))

    att = stacked["estimator_att_cache"]
    trimmed = torch.cat((att[..., :prompt_len, :], att[..., -4:, :]), dim=-2)
    for row, request in enumerate(restored):
        expected = torch.cat(
            (trimmed[:, :, :, row : row + 1], trimmed[:, :, :, batch_size + row : batch_size + row + 1]),
            dim=3,
        ).to(attention_dtype)
        assert request["estimator_att_cache"].dtype == attention_dtype
        torch.testing.assert_close(request["estimator_att_cache"], expected)
        torch.testing.assert_close(
            request["estimator_cnn_cache"],
            torch.cat(
                (
                    stacked["estimator_cnn_cache"][:, :, row : row + 1],
                    stacked["estimator_cnn_cache"][:, :, batch_size + row : batch_size + row + 1],
                ),
                dim=2,
            ),
        )
    untrimmed = adapter._split_flow_cache(stacked, batch_size, estimator_att_keep=(frames, 4))
    assert untrimmed[0]["estimator_att_cache"].shape[-2] == frames


def test_bfloat16_estimator_attention_cache_materializes_only_current_timestep():
    token2wav = _FakeToken2Wav()
    adapter = BatchedToken2Wav(token2wav, bfloat16_attention_cache=True)
    prompt = adapter.prepare_prompt("shared", "/fake/prompt.wav")
    states = adapter.setup_batch(prompt, 2)

    assert all(state.flow_cache["estimator_att_cache"].dtype == torch.bfloat16 for state in states)
    # Both requests start from the one shared prompt state.
    assert states[0] is states[1]

    stacked = adapter._stack_flow_cache(states)
    stacked["estimator_att_cache"] = adapter._stack_estimator_att(
        [state.flow_cache["estimator_att_cache"] for state in states]
    )
    assert stacked["estimator_att_cache"].dtype == torch.bfloat16
    restored = adapter._split_flow_cache(stacked, 2)
    for original, round_tripped in zip(states, restored, strict=True):
        assert round_tripped["estimator_att_cache"].dtype == torch.bfloat16
        torch.testing.assert_close(
            round_tripped["estimator_att_cache"],
            original.flow_cache["estimator_att_cache"],
        )

    _, next_states = adapter.decode_batch(
        torch.tensor([[10, 11], [20, 21]]),
        prompt,
        states,
        last_chunk=False,
    )
    assert all(state.flow_cache["estimator_att_cache"].dtype == torch.bfloat16 for state in next_states)
    assert (
        next_states[0].flow_cache["estimator_att_cache"].data_ptr()
        != next_states[1].flow_cache["estimator_att_cache"].data_ptr()
    )
    assert token2wav.flow.decoder.estimator.attention_cache_dtypes[-2:] == [torch.float32, torch.float32]


@pytest.mark.parametrize("options,dtype", [({}, torch.float32), ({"bfloat16_attention_cache": True}, torch.bfloat16)])
def test_estimator_attention_cache_materializes_each_timestep(options, dtype):
    adapter = BatchedToken2Wav(_FakeToken2Wav(), **options)

    _, estimator_cnn, estimator_att = adapter._decode_cfm(
        torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]]),
        torch.ones((2, 1)),
        torch.zeros((2, 1, 2)),
        cnn_cache=None,
        att_cache=None,
    )

    assert estimator_cnn.dtype == torch.float32
    assert estimator_att.dtype == dtype
    # ``(n_t, depth, 2, rows, heads, frames, head_dim)`` on the split layout.
    assert estimator_att.shape[:4] == (2, 1, 2, 4)


def test_model_preserves_output_slots_and_prefers_runtime_codes():
    model, token2wav = _model()
    output = _forward(
        model,
        [_info("a", 0, [10, 11]), _info("b", 0, [20, 21])],
        placeholder_counts=[3, 1],
    )

    audios = output.multimodal_outputs["model_outputs"]
    assert len(audios) == 2
    assert len(output.multimodal_outputs["sr"]) == 2
    assert all(sr.item() == 24000 for sr in output.multimodal_outputs["sr"])
    assert all(audio.dtype == torch.float32 for audio in audios)
    # Fake CFM uses two Euler steps whose deltas sum to one. Its conditional
    # row is mu and its unconditional row is zero, so CFG produces 1.7 * mu.
    torch.testing.assert_close(audios[0][0], torch.tensor(1.7 * 10))
    torch.testing.assert_close(audios[1][0], torch.tensor(1.7 * 20))
    assert token2wav.flow.encoder.calls[-1] == 2


@pytest.mark.parametrize("text_without_audio", [False, True])
def test_code2wav_projects_duplex_metadata_to_final_audio_output(text_without_audio):
    model, token2wav = _model()
    segment = _info("duplex", 0, [10, 11])
    segment_text_utf8 = torch.tensor(list(b"hello"), dtype=torch.uint8)
    segment["meta"].update(
        {
            "duplex_epoch": 3,
            "duplex_turn_id": 7,
            "llm_output_text_utf8": segment_text_utf8,
            "tts_is_last_chunk": True,
            "turn_end": False,
            "text_without_audio": text_without_audio,
        }
    )

    segment_output = _forward(model, [segment])

    assert segment_output.multimodal_outputs["meta.turn_end"][0].item() is False
    assert segment_output.multimodal_outputs["meta.text_without_audio"][0].item() is text_without_audio
    # A Talker unit boundary only drains pending codec tokens. The official
    # streaming path keeps Token2wav open until the assistant turn ends.
    assert token2wav.flow.encoder.last_chunk_calls[-1] is False
    assert "duplex" in model._states

    final = _info("duplex", 1, [12, 13], last_chunk=True)
    final["meta"].update(segment["meta"])
    final["meta"]["chunk_seq"] = 1
    final["meta"]["last_chunk"] = True
    final["meta"]["turn_end"] = True
    output = _forward(model, [final])

    payload = output.multimodal_outputs
    assert "meta" not in payload
    assert payload["meta.duplex_epoch"][0].item() == 3
    assert payload["meta.duplex_turn_id"][0].item() == 7
    torch.testing.assert_close(
        payload["meta.llm_output_text_utf8"][0],
        segment_text_utf8,
    )
    assert payload["meta.tts_is_last_chunk"][0].item() is True
    assert payload["meta.duplex_audio_cache_epoch"][0].item() == final["meta"]["cache_epoch"]
    assert payload["meta.duplex_audio_chunk_seq"][0].item() == 1
    assert payload["meta.turn_end"][0].item() is True
    assert payload["meta.text_without_audio"][0].item() is text_without_audio
    assert token2wav.flow.encoder.last_chunk_calls[-1] is True
    assert "duplex" not in model._states


def test_initial_empty_segment_marker_initializes_stream_without_audio():
    model, token2wav = _model()
    boundary = _info("duplex", 0, [])
    boundary["meta"].update(
        {
            "code_flat_numel": 0,
            "tts_is_last_chunk": True,
            "turn_end": False,
        }
    )

    output = _forward(model, [boundary])

    assert output.multimodal_outputs["model_outputs"][0].numel() == 0
    assert "duplex" in model._states
    assert token2wav.hift.calls == []

    resumed = _info(
        "duplex",
        1,
        [4218, 4218, 4218, 10, 11, 12, 13, 14],
    )
    output = _forward(model, [resumed])

    assert output.multimodal_outputs["model_outputs"][0].numel() > 0
    assert "duplex" in model._states


@pytest.mark.parametrize("setup_cache_size,expected_calls", [(0, [1, 1, 1]), (1, [1])])
def test_initial_empty_segment_markers_respect_initial_batch_limit(setup_cache_size, expected_calls):
    model, token2wav = _model(initial=2, setup_cache_size=setup_cache_size)
    setup_batches: list[int] = []
    setup_batch = model.backend.setup_batch

    def record_setup(features, batch_size):
        setup_batches.append(batch_size)
        return setup_batch(features, batch_size)

    model.backend.setup_batch = record_setup
    names = ["a", "b", "c", "d", "e"]
    boundaries = []
    for name in names:
        boundary = _info(name, 0, [])
        boundary["meta"].update(
            {
                "code_flat_numel": 0,
                "tts_is_last_chunk": True,
                "turn_end": False,
            }
        )
        boundaries.append(boundary)

    output = _forward(model, boundaries)

    assert setup_batches == [2, 2, 1]
    # One shared prompt solve per setup, or one in all with the setup cache.
    assert token2wav.flow.encoder.calls == expected_calls
    assert [audio.numel() for audio in output.multimodal_outputs["model_outputs"]] == [0] * len(names)
    assert set(model._states) == set(names)


def test_shared_runtime_prompt_recreates_missing_file_before_second_owner(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    model, _ = _model(runtime_prompt_cache_size=0)
    reference = torch.tensor([0.0, 0.25, -0.25, 0.0])

    first = _info("voice-a", 0, [10, 11])
    first["codes"]["ref"] = reference
    first["meta"]["ref_audio_sr"] = 16000
    first["meta"].pop("prompt_cache_id")
    _forward(model, [first], request_ids=["internal-a"])

    prompt_key = model._request_prompt_keys["internal-a"]
    prompt_path = Path(model._runtime_prompts[prompt_key].path)
    prompt_path.unlink()

    second = _info("voice-b", 0, [12, 13])
    second["codes"]["ref"] = reference
    second["meta"]["ref_audio_sr"] = 16000
    second["meta"].pop("prompt_cache_id")
    _forward(model, [second], request_ids=["internal-b"])

    assert prompt_path.is_file()
    assert model._runtime_prompts[prompt_key].owners == {"internal-a", "internal-b"}

    model.on_requests_finished(["internal-a"])
    assert prompt_path.is_file()
    assert model._runtime_prompts[prompt_key].owners == {"internal-b"}

    model.on_requests_finished(["internal-b"])
    assert not prompt_path.exists()
    assert prompt_key not in model._runtime_prompts


def test_runtime_prompt_write_failure_does_not_publish_partial_file(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    model, _ = _model()
    reference = torch.tensor([0.0, 0.25, -0.25, 0.0])

    def fail_after_partial_write(path, *_args, **_kwargs):
        Path(path).write_bytes(b"partial")
        raise OSError("simulated write failure")

    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav.sf.write",
        fail_after_partial_write,
    )

    with pytest.raises(OSError, match="simulated write failure"):
        model._materialize_runtime_prompt(reference, 16000)

    assert len(model._runtime_prompts) == 1
    entry = next(iter(model._runtime_prompts.values()))
    assert not Path(entry.path).exists()
    assert list(Path(entry.path).parent.iterdir()) == []


def test_runtime_prompt_files_are_isolated_between_model_instances(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    first_model, _ = _model(runtime_prompt_cache_size=0)
    second_model, _ = _model(runtime_prompt_cache_size=0)
    reference = torch.tensor([0.0, 0.25, -0.25, 0.0])

    _forward(first_model, [_runtime_ref_info("voice-a", reference)], request_ids=["internal-a"])
    _forward(second_model, [_runtime_ref_info("voice-b", reference)], request_ids=["internal-b"])

    first_key = first_model._request_prompt_keys["internal-a"]
    second_key = second_model._request_prompt_keys["internal-b"]
    first_path = Path(first_model._runtime_prompts[first_key].path)
    second_path = Path(second_model._runtime_prompts[second_key].path)
    assert first_key == second_key
    assert first_path != second_path
    assert first_path.is_file()
    assert second_path.is_file()

    first_model.on_requests_finished(["internal-a"])
    assert not first_path.exists()
    assert second_path.is_file()

    second_model.on_requests_finished(["internal-b"])
    assert not second_path.exists()


def test_mixed_final_exact_buckets_keep_order_and_release_only_final_states():
    model, _ = _model()
    _forward(
        model,
        [_info(name, 0, [index + 1, index + 2]) for index, name in enumerate(("a", "b", "c", "d"))],
    )
    output = _forward(
        model,
        [
            _info("a", 1, [11, 12]),
            _info("c", 1, [31, 32, 33], last_chunk=True),
            _info("b", 1, [21, 22]),
            _info("d", 1, [41, 42, 43], last_chunk=True),
        ],
    )

    audios = output.multimodal_outputs["model_outputs"]
    window = torch.hamming_window(4, periodic=False)
    overlap_scale = 1.7 * (window[0] + window[2])
    expected = torch.tensor([1, 3, 2, 4], dtype=torch.float32) * overlap_scale
    actual = torch.stack([audio[0] for audio in audios])
    torch.testing.assert_close(actual, expected)
    assert set(model._states) == {"a", "b"}


def test_empty_final_sentinel_emits_empty_and_releases_state_without_compute():
    model, token2wav = _model()
    _forward(model, [_info("a", 0, [1, 2]), _info("b", 0, [3, 4])])
    hift_calls = list(token2wav.hift.calls)
    output = _forward(
        model,
        [
            _info("a", 1, [], last_chunk=True),
            _info("b", 1, [], last_chunk=True),
        ],
    )

    assert [audio.numel() for audio in output.multimodal_outputs["model_outputs"]] == [0, 0]
    assert model._states == {}
    assert token2wav.hift.calls == hift_calls


def test_empty_final_ignores_generation_scheduler_placeholder_token():
    model, _ = _model()
    _forward(model, [_info("a", 0, [1, 2]), _info("b", 0, [3, 4])])
    infos = [_info("a", 1, [], last_chunk=True), _info("b", 1, [], last_chunk=True)]
    for info in infos:
        info.pop("codes")
        info["meta"]["code_flat_numel"] = 0

    output = _forward(model, infos, placeholder_counts=[1, 1])

    assert [audio.numel() for audio in output.multimodal_outputs["model_outputs"]] == [0, 0]
    assert model._states == {}


@pytest.mark.parametrize(
    "info",
    [
        # The runner injects the engine request id on every step (GPU
        # _preprocess, NPU _gather_runtime_additional_information)...
        {"request_id": "a", "meta": {"request_id": "a"}},
        # Runtime snapshot bookkeeping alone is not a Talker payload.
        {
            "request_id": "a",
            "meta": {
                "request_id": "a",
                "num_processed_tokens": 0,
                "resumable": True,
            },
        },
        # ...but a pre-warm step can also reach the model with nothing at all.
        {},
    ],
)
def test_prewarm_placeholder_step_emits_silence_without_touching_state(info):
    # async-chunk pre-warm submits Stage 2 with a reserved placeholder prompt.
    # If it gets scheduled before the first codec window lands, those reserved
    # tokens must neither be vocoded nor held to the codec payload contract.
    model, token2wav = _model()

    output = _forward(model, [info], request_ids=["a"])

    assert output.multimodal_outputs["model_outputs"][0].numel() == 0
    assert model._states == {}
    assert token2wav.hift.calls == []


def test_metadata_only_payload_still_decodes_codec_from_prompt_tokens():
    # The connector strips 1-D codec tensors out of additional_information and
    # leaves them in the prompt tokens, so a real chunk reaches the model as
    # producer metadata plus input ids. It must still be vocoded.
    model, _ = _model()
    info = {
        "request_id": "a",
        "meta": {
            "request_id": "a",
            "chunk_seq": 0,
            "code_flat_numel": 2,
            "prompt_cache_id": "shared",
        },
    }

    output = _forward(model, [info], placeholder_counts=[2])

    assert output.multimodal_outputs["model_outputs"][0].numel() > 0
    assert set(model._states) == {"a"}


def test_non_final_chunk_shorter_than_lookahead_window_is_rejected():
    token2wav = _FakeToken2Wav()
    token2wav.flow.encoder.pre_lookahead_layer = SimpleNamespace(pre_lookahead_len=3)
    adapter = BatchedToken2Wav(token2wav)
    prompt = adapter.prepare_prompt("shared", "/fake/prompt.wav")
    states = adapter.setup_batch(prompt, 1)

    with pytest.raises(RuntimeError, match="chunk_below_lookahead_window"):
        adapter.decode_batch(torch.tensor([[10]]), prompt, states, last_chunk=False)

    # The final chunk is zero-padded by the encoder, so it stays decodable.
    audios, _ = adapter.decode_batch(torch.tensor([[10]]), prompt, states, last_chunk=True)
    assert len(audios) == 1


def test_forward_builds_backend_when_weight_loading_was_skipped(monkeypatch):
    # load_format=dummy never calls load_weights(), so Stage 2 would otherwise
    # reach its first request with no Token2wav assets at all.
    model = MiniCPMO45Code2Wav(vllm_config=_config())
    token2wav = _FakeToken2Wav()
    builds = 0

    def build_backend():
        nonlocal builds
        builds += 1
        model.backend = BatchedToken2Wav(token2wav)

    monkeypatch.setattr(model, "_build_backend", build_backend)

    output = _forward(model, [_info("a", 0, [10, 11])])
    _forward(model, [_info("a", 1, [12, 13])])

    assert builds == 1
    assert output.multimodal_outputs["model_outputs"][0].numel() > 0


@pytest.mark.parametrize(
    ("info", "reason"),
    [
        (_info("a", 0, [1, 2], cache_epoch=-1), "negative_stream_position"),
        (_info("a", 0, [1, 2]), "stale_or_reordered_chunk"),
        (_info("a", 2, [1, 2]), "stale_or_reordered_chunk"),
    ],
)
def test_stale_epoch_and_reordered_chunks_are_rejected(info, reason):
    model, _ = _model()
    _forward(model, [_info("a", 0, [1, 2]), _info("b", 0, [3, 4])])

    with pytest.raises(RuntimeError, match=reason):
        _forward(model, [info, _info("b", 1, [3, 4])])


def test_singleton_and_mixed_shape_buckets_use_same_batched_backend_without_fallback():
    model, token2wav = _model()
    _forward(model, [_info("a", 0, [1, 2]), _info("b", 0, [3, 4])])
    output = _forward(model, [_info("a", 1, [5, 6]), _info("b", 1, [7, 8, 9])])

    assert len(output.multimodal_outputs["model_outputs"]) == 2
    # Exact-shape buckets execute independently but both use the same vectorized
    # adapter; there is no Token2wav.stream/__call__ fallback.
    assert token2wav.hift.calls[-2:] == [1, 1]


def test_initial_batch_limit_allows_later_full_batch():
    model, token2wav = _model(initial=4)
    names = [f"request-{index}" for index in range(8)]

    for chunk_seq in (0, 1):
        infos = [_info(name, chunk_seq, [1, 2]) for name in names]
        _forward(model, infos)
        assert token2wav.hift.calls[-2:] == [4, 4]

    token2wav.hift.calls.clear()
    _forward(model, [_info(name, 2, [1, 2]) for name in names])
    assert token2wav.hift.calls == [8]


def test_initial_batch_partition_preserves_minimum():
    model, token2wav = _model(initial=4, minimum=3)
    names = [f"request-{index}" for index in range(6)]

    _forward(model, [_info(name, 0, [1, 2]) for name in names])

    assert token2wav.hift.calls == [3, 3]


def test_initial_batch_partition_rejects_impossible_remainder():
    model, _ = _model(initial=4, minimum=3)
    names = [f"request-{index}" for index in range(5)]

    with pytest.raises(RuntimeError, match="initial_batch_partition_below_minimum"):
        _forward(model, [_info(name, 0, [1, 2]) for name in names])


@pytest.mark.parametrize("chunk_seqs", [[0, 2, 2, 2], [0, 0, 0, 2]])
def test_initial_steady_partition_rejects_undersized_wave(chunk_seqs):
    model, _ = _model(initial=4, minimum=3)
    bucket = [SimpleNamespace(chunk_seq=chunk_seq) for chunk_seq in chunk_seqs]

    with pytest.raises(RuntimeError, match="decode_wave_below_minimum"):
        list(model._iter_decode_batches([bucket]))


def test_backend_failure_does_not_commit_any_request_state(monkeypatch):
    model, _ = _model()
    _forward(
        model,
        [
            _info("a", 0, [1, 2], cache_epoch=0),
            _info("b", 0, [2, 3], cache_epoch=0),
            _info("c", 0, [3, 4], cache_epoch=1),
            _info("d", 0, [4, 5], cache_epoch=1),
        ],
    )
    before = dict(model._states)
    original = model.backend.decode_batch
    call_count = 0

    def fail(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("injected failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(model.backend, "decode_batch", fail)
    with pytest.raises(RuntimeError, match="injected failure"):
        _forward(
            model,
            [
                _info("a", 1, [5, 6]),
                _info("b", 1, [7, 8]),
                _info("c", 1, [9, 10], cache_epoch=1),
                _info("d", 1, [12, 13], cache_epoch=1),
            ],
        )
    assert call_count == 2
    assert model._states == before


def test_cleanup_and_profile_output_are_aligned():
    model, _ = _model()
    _forward(model, [_info("a", 0, [1, 2]), _info("b", 0, [3, 4])])
    model.on_requests_finished(["a"])
    assert set(model._states) == {"b"}

    profile = model(
        input_ids=torch.zeros(5, dtype=torch.long),
        seq_token_counts=[2, 3],
    )
    assert [audio.numel() for audio in profile.multimodal_outputs["model_outputs"]] == [0, 0]
    assert set(model._states) == {"b"}


def test_cleanup_uses_generation_runner_internal_request_ids():
    model, _ = _model()
    _forward(
        model,
        [_info("external-a", 0, [1, 2]), _info("external-b", 0, [3, 4])],
        request_ids=["internal-a", "internal-b"],
    )

    model.on_requests_finished(["internal-a"])

    assert set(model._states) == {"internal-b"}


def test_reference_voice_and_duplex_metadata_follow_request_lifecycle():
    model, _ = _model(runtime_prompt_cache_size=0)
    first = _info("voice-a", 0, [1, 2])
    first["codes"]["ref"] = torch.linspace(-0.1, 0.1, 160)
    segment_text_utf8 = torch.tensor(list(b"hello"), dtype=torch.uint8)
    first["meta"].update(
        ref_audio_sr=16000,
        llm_output_text_utf8=segment_text_utf8,
        duplex_turn_id=7,
        duplex_epoch=3,
    )
    first["meta"].pop("prompt_cache_id")

    output = _forward(model, [first])
    prompt_key = model._request_prompt_keys["voice-a"]
    prompt = model._runtime_prompts[prompt_key]
    prompt_cache_id, prompt_wav = prompt.cache_id, prompt.path
    assert prompt_cache_id.startswith("runtime-ref-")
    assert Path(prompt_wav).is_file()
    torch.testing.assert_close(
        output.multimodal_outputs["meta.llm_output_text_utf8"][0],
        segment_text_utf8,
    )
    assert output.multimodal_outputs["meta.duplex_turn_id"][0].item() == 7
    assert output.multimodal_outputs["meta.duplex_epoch"][0].item() == 3

    final = _info("voice-a", 1, [3, 4], last_chunk=True)
    final["meta"].pop("prompt_cache_id")
    final["meta"]["tts_is_last_chunk"] = True
    output = _forward(model, [final])

    assert output.multimodal_outputs["meta.tts_is_last_chunk"][0].item() is True
    assert model._request_prompt_keys["voice-a"] == prompt_key
    model.on_requests_finished(["voice-a"])
    assert "voice-a" not in model._request_prompt_keys
    assert prompt_key not in model._runtime_prompts
    assert not Path(prompt_wav).exists()
    assert (prompt_cache_id, prompt_wav) not in model.backend._prompt_features


def _eager_cfm_wrapper(estimator: nn.Module) -> SimpleNamespace:
    """A CFM graph wrapper that honours the contract but runs eagerly.

    ``_decode_cfm`` only takes the padded path when a wrapper is present, so
    CPU tests that need that path (CUDA graphs are unavailable here) supply
    this in place of the real wrapper.
    """

    def replay(estimator_input, time_emb, cnn_cache, att_cache, cnn_out, att_out, attn_mask=None):
        output = _eager_blocks_forward_chunk(
            estimator,
            estimator_input,
            time_emb,
            attn_mask,
            cnn_cache,
            att_cache,
            cnn_out,
            att_out,
        )
        return output, cnn_out, att_out

    return SimpleNamespace(enabled=True, replay=replay)


def _padded_decode_adapter(bucket_frames: int) -> tuple[BatchedToken2Wav, int, int]:
    """Build an adapter over a real ``DiT`` that exercises the CFM path.

    Returns the adapter, the valid width, and the padding width. Every call
    seeds the same way, so two adapters built here agree on weights and noise.
    """
    for name in ("cosyvoice2.flow.decoder_dit", "stepaudio2.cosyvoice2.flow.decoder_dit"):
        try:
            import importlib

            decoder_dit = importlib.import_module(name)
            break
        except ImportError:
            pass
    else:
        decoder_dit = pytest.importorskip("cosyvoice2.flow.decoder_dit")
    DiT = decoder_dit.DiT

    torch.manual_seed(23)
    estimator = DiT(
        in_channels=4,
        out_channels=1,
        depth=2,
        num_heads=2,
        head_dim=2,
        hidden_size=4,
    ).eval()
    token2wav = _FakeToken2Wav()
    token2wav.flow.decoder.estimator = estimator
    token2wav.flow.decoder.rand_noise = torch.randn(1, 1, 160)
    adapter = BatchedToken2Wav(token2wav)
    adapter._cfm_graph_wrapper = _eager_cfm_wrapper(estimator)
    adapter._cfm_graph_bucket_frames = bucket_frames
    mel_frames = 51  # the 16-frame grid pads this to 64
    pad_frames = (-(-mel_frames // 16) * 16 - mel_frames) if bucket_frames else 0
    return adapter, mel_frames, pad_frames


@pytest.mark.parametrize("disable_during_setup", [False, True], ids=["after-setup", "during-setup"])
@pytest.mark.parametrize("grouped", [False, True], ids=["single-prompt", "grouped-prompts"])
def test_setup_cache_misses_when_cfm_graph_padding_is_disabled(monkeypatch, disable_during_setup, grouped):
    adapter, _, _ = _padded_decode_adapter(bucket_frames=16)
    adapter.flow.decoder.rand_noise = torch.randn(1, 1, 400)
    prompt = token2wav_module.PromptFeatures(
        cache_key=("voice", "voice.wav"),
        # The fake encoder consumes one of the three appended lookahead tokens.
        speech_tokens=torch.full((1, 298), 5, dtype=torch.long),
        speaker_embedding=torch.ones(1, 1),
        mels=torch.ones(1, 300, 1),
    )
    wrapper = adapter._cfm_graph_wrapper
    if disable_during_setup:
        replay = wrapper.replay

        def replay_then_disable(*args, **kwargs):
            result = replay(*args, **kwargs)
            wrapper.enabled = False
            return result

        monkeypatch.setattr(wrapper, "replay", replay_then_disable)

    def setup():
        return adapter.setup_prompts([prompt], 4) if grouped else adapter.setup_batch(prompt, 1)

    with torch.no_grad():
        padded = setup()
        assert padded[0].flow_cache["estimator_att_cache"].shape[-2] == 304
        padded_keys = list(adapter._setup_cache)
        # has_cached_setup agrees with setup_batch's key, padding included.
        assert adapter.has_cached_setup(prompt) is not disable_during_setup

        wrapper.enabled = False
        assert not adapter.has_cached_setup(prompt)
        unpadded = setup()
        assert adapter.has_cached_setup(prompt)
        reused = setup()

    assert unpadded[0].flow_cache["estimator_att_cache"].shape[-2] == 300
    assert unpadded[0] is not padded[0]
    assert reused[0] is unpadded[0]
    assert adapter.flow.encoder.calls == [1, 1]
    assert padded_keys == [(prompt.cache_key, 16)]
    assert list(adapter._setup_cache) == [(prompt.cache_key, 0)]


def test_grouped_setup_snapshots_padding_policy_per_microbatch(monkeypatch):
    adapter, _, _ = _padded_decode_adapter(bucket_frames=16)
    adapter.flow.decoder.rand_noise = torch.randn(1, 1, 400)
    adapter._setup_cache_size = 3
    prompts = [
        PromptFeatures(
            cache_key=(str(row), f"voice-{row}.wav"),
            speech_tokens=torch.full((1, 298), 5, dtype=torch.long),
            speaker_embedding=torch.ones(1, 1),
            mels=torch.ones(1, 300, 1),
        )
        for row in range(3)
    ]
    wrapper = adapter._cfm_graph_wrapper
    replay = wrapper.replay

    def replay_then_disable(*args, **kwargs):
        result = replay(*args, **kwargs)
        wrapper.enabled = False
        return result

    monkeypatch.setattr(wrapper, "replay", replay_then_disable)
    with torch.no_grad():
        states = adapter.setup_prompts(prompts, 2)

    assert adapter.flow.encoder.calls == [2, 1]
    assert [state.flow_cache["estimator_att_cache"].shape[-2] for state in states] == [304, 304, 300]
    assert list(adapter._setup_cache) == [
        (prompt.cache_key, policy) for prompt, policy in zip(prompts, (16, 16, 0), strict=True)
    ]
    assert [adapter.has_cached_setup(prompt) for prompt in prompts] == [False, False, True]


@pytest.mark.parametrize("with_graph_wrapper", [False, True], ids=["eager", "graph-contract"])
def test_cfm_stream_does_not_use_upstream_attention_buffers(with_graph_wrapper):
    from vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav import drop_upstream_chunk_att_buffers

    adapter, mel_frames, _ = _padded_decode_adapter(bucket_frames=0)
    if not with_graph_wrapper:
        adapter._cfm_graph_wrapper = None
    decoder = adapter.flow.decoder
    # The real DiT owns one buffer; stand in for the upstream CFM's other one.
    decoder.register_buffer("att_cache_buffer", torch.ones(8), persistent=False)
    mu = torch.randn(1, 1, mel_frames)
    cond = torch.zeros_like(mu)
    speakers = torch.randn(1, 1)

    def decode_stream():
        cnn = att = None
        outputs = []
        for _ in range(3):
            result = adapter._decode_cfm(mu, speakers, cond, cnn_cache=cnn, att_cache=att)
            _, cnn, att = result
            # Retain snapshots across subsequent cache writes.
            outputs.append(tuple(value.clone() for value in result))
        return outputs

    with torch.no_grad():
        expected = decode_stream()
        assert drop_upstream_chunk_att_buffers(adapter.flow) > 0
        assert not hasattr(decoder, "att_cache_buffer")
        assert not hasattr(decoder.estimator, "att_cache_buffer")
        actual = decode_stream()
    for actual_chunk, expected_chunk in zip(actual, expected, strict=True):
        for actual_tensor, expected_tensor in zip(actual_chunk, expected_chunk, strict=True):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)


def test_padded_chunk_keeps_the_cross_chunk_caches_on_the_valid_boundary():
    """Caches the next chunk reads must not carry padding.

    The padded steps still run, so ``step_cnn``/``step_att`` come back with
    padding-derived values in them. Unless those positions are cleared, the
    following chunk consumes them as its keys and as its CNN left context.
    This drives a padded chunk through the real ``DiT`` and checks both caches
    at the boundary.
    """
    adapter, mel_frames, pad_frames = _padded_decode_adapter(bucket_frames=16)
    assert pad_frames == 13

    mu = torch.randn(1, 1, mel_frames)
    cond = torch.zeros(1, 1, mel_frames)
    speakers = torch.randn(1, 1)
    with torch.no_grad():
        x, cnn, att = adapter._decode_cfm(mu, speakers, cond, cnn_cache=None, att_cache=None)

    assert int(x.shape[2]) == mel_frames
    # ``att`` is the stacked ``(n_t, depth, K/V, 2B, heads, frames, head_dim)``
    # cache, so the padded frames live on the second-to-last axis.
    assert int(att.shape[5]) == mel_frames + pad_frames
    # These columns become the next chunk's keys.
    assert torch.count_nonzero(att[..., mel_frames : mel_frames + pad_frames, :]) == 0
    # This tail becomes the next chunk's CNN left context.
    assert torch.count_nonzero(cnn[..., -pad_frames:]) == 0
    # Per-request history must preserve the same masked padding for later chunks.
    with torch.no_grad():
        _, _, rows = adapter._decode_cfm(mu, speakers, cond, cnn_cache=None, att_cache=[att[..., :0, :]])
    assert torch.equal(rows[0], att)


def test_padding_does_not_change_the_valid_frames():
    """A padded chunk returns the same valid frames as an exact-width one.

    Masking takes the padded keys out of the attention and the padded CNN tail
    never reaches the valid positions, so the only difference between the two
    runs is the capture shape -- not the audio the chunk produces.
    """
    padded, mel_frames, pad_frames = _padded_decode_adapter(bucket_frames=16)
    exact, _, exact_pad = _padded_decode_adapter(bucket_frames=0)
    assert pad_frames == 13
    assert exact_pad == 0

    mu = torch.randn(1, 1, mel_frames, generator=torch.Generator().manual_seed(5))
    cond = torch.zeros(1, 1, mel_frames)
    speakers = torch.randn(1, 1, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        padded_x, _, _ = padded._decode_cfm(mu, speakers, cond, cnn_cache=None, att_cache=None)
        exact_x, _, _ = exact._decode_cfm(mu, speakers, cond, cnn_cache=None, att_cache=None)

    assert int(padded_x.shape[2]) == int(exact_x.shape[2]) == mel_frames
    assert torch.allclose(padded_x, exact_x, atol=1e-5)


def test_decode_ragged_batch_mixed_onset_and_continuation():
    """Ragged batch merging fresh onset and continuation states does not crash stacking conformer caches."""
    adapter = BatchedToken2Wav(_FakeToken2Wav())
    _enable_fake_ragged_kernel(adapter)
    prompt = adapter.prepare_prompt("shared_p", "/fake/prompt.wav")
    onset_states = adapter.setup_batch(prompt, 1)
    state_onset = onset_states[0]

    # Run one decode step on another state so its conformer/estimator caches advance.
    cont_states_init = adapter.setup_batch(prompt, 1)
    _, cont_states = adapter.decode_batch(
        torch.tensor([[10, 11]]),
        prompt,
        cont_states_init,
        last_chunk=False,
    )
    state_continuation = cont_states[0]

    # Verify conformer caches have mismatched shapes between onset and continuation states.
    assert (
        state_onset.flow_cache["conformer_att_cache"].shape
        != state_continuation.flow_cache["conformer_att_cache"].shape
    )

    # Ragged decode with both onset and continuation states in a single batch.
    audios, next_states = adapter.decode_ragged_batch(
        [torch.tensor([20, 21]), torch.tensor([30, 31])],
        prompt,
        [state_onset, state_continuation],
        last_chunks=[False, False],
    )
    assert len(audios) == 2
    assert len(next_states) == 2


@pytest.mark.parametrize(
    "widths,finals,padded_rows",
    [
        ([2], [True], [0]),  # A lone tail keeps the original padded route.
        ([3, 2], [False, True], [0, 1]),
        ([1, 3], [True, False], []),  # A one-token tail cannot use the padded CNN cache.
        ([2, 3, 3], [True, False, False], [0, 1, 2]),
        ([2, 3, 3, 3], [True, False, False, False], [0, 1, 2, 3]),
        ([3, 2, 3, 3], [False, True, True, False], [0, 1, 2, 3]),
        ([3, 3], [False, False], []),
        ([2, 3], [True, True], [0, 1]),
        ([2, 2], [True, False], [0]),  # Short continuation.
        ([2, 3, 3, 3, 3], [True, False, False, False, False], [0]),
    ],
)
def test_ragged_padded_flow_routes(monkeypatch, widths, finals, padded_rows):
    _check_padded_flow_route(monkeypatch, widths, finals, padded_rows)


@pytest.mark.parametrize(
    "history,lookahead",
    [
        (0, 1),  # No history.
        (3, 1),  # The two encoder rates require an even history.
        (6, 1),  # History exceeds the captured capacity.
        (4, 2),  # Only one valid frame remains for the continuation CNN cache.
    ],
)
def test_ragged_padded_flow_ineligible_continuation(monkeypatch, history, lookahead):
    # A rejected continuation must not prevent the other row from using the padded tail graph.
    _check_padded_flow_route(monkeypatch, [3, 2], [False, True], [1], history=history, lookahead=lookahead)


@pytest.mark.parametrize(
    "widths,finals,lookahead,padded_rows",
    [
        pytest.param([3, 3, 2], [False, False, True], 2, [2], id="one-valid-frame-tail-only"),
        pytest.param([3, 3], [False, False], 2, [], id="one-valid-frame-no-padding"),
        pytest.param([3, 3], [False, False], 1, [0, 1], id="two-valid-frames-allow-padding"),
    ],
)
def test_ragged_padded_flow_continuation_fallback(monkeypatch, widths, finals, lookahead, padded_rows):
    _check_padded_flow_route(monkeypatch, widths, finals, padded_rows, lookahead=lookahead, padded_continuations=True)


@torch.inference_mode()
def _check_padded_flow_route(
    monkeypatch, widths, finals, padded_rows, *, history=None, lookahead=1, padded_continuations=False
):
    adapter = BatchedToken2Wav(_FakeToken2Wav()).eval()
    _enable_fake_ragged_kernel(adapter)
    prompt = adapter.prepare_prompt("shared", "/fake/prompt.wav")
    states = adapter.setup_batch(prompt, len(widths))
    if history is not None:
        # setup_batch shares a read-only prompt state. Change only the first row.
        flow = states[0].flow_cache.copy()
        att = flow["conformer_att_cache"]
        flow["conformer_att_cache"] = att.new_zeros((*att.shape[:3], history, att.shape[4]))
        states[0] = token2wav_module.BatchedToken2WavState(flow, states[0].hift_cache)
    tokens = [torch.arange(width) + 10 * (row + 1) for row, width in enumerate(widths)]
    monkeypatch.setattr(adapter, "_pre_lookahead_len", lambda: lookahead)
    adapter._chunk_encoder_steady_width = 3
    adapter._padded_flow_history = 4
    adapter._padded_flow_encoder = Mock()
    adapter._padded_flow_continuations = padded_continuations
    adapter._tail_encoder_graph = Mock()
    calls = []

    def padded(ids, group_states, flags):
        calls.append([int(code[0]) for code in ids])
        assert flags == [finals[i] for i in padded_rows]
        return [
            adapter._encode_chunk_eager(
                code.unsqueeze(0),
                last_chunk=last,
                cnn_cache=state.flow_cache["conformer_cnn_cache"],
                att_cache=state.flow_cache["conformer_att_cache"],
            )
            for code, state, last in zip(ids, group_states, flags, strict=True)
        ]

    monkeypatch.setattr(adapter, "_encode_padded_flow_chunks", padded)
    _, outputs = adapter.decode_ragged_batch(tokens, prompt, states, last_chunks=finals)
    adapter._tail_encoder_graph.run.assert_not_called()
    assert calls == ([[int(tokens[i][0]) for i in padded_rows]] if padded_rows else [])
    for code, state in zip(tokens, outputs, strict=True):
        assert state.flow_cache["conformer_cnn_cache"].item() == code[0].item()


def test_row_offset_fallback_reaches_eager_when_replay_declines():
    """Declined Whole-Euler replay must eager-solve, not recurse through per-offset grouping."""
    adapter = BatchedToken2Wav(_FakeToken2Wav(), cfm_graph_config={"row_offset_merge": True})
    _enable_fake_ragged_kernel(adapter)
    mu, speakers, cond = torch.ones((2, 1, 2)), torch.ones((2, 1)), torch.zeros((2, 1, 2))
    _, _, stacked = adapter._decode_cfm(mu, speakers, cond, cnn_cache=None, att_cache=None)
    # Per-request rows carry ``(n_t, depth, K/V, 2 CFG, ...)``; the stacked
    # cache holds ``[cond x B | uncond x B]`` on axis 3.
    equal_rows = [
        torch.cat((stacked[:, :, :, row : row + 1], stacked[:, :, :, 2 + row : 3 + row]), dim=3) for row in range(2)
    ]
    mixed_rows = [equal_rows[0], torch.nn.functional.pad(equal_rows[1], (0, 0, 0, 3))]
    adapter._whole_euler_graph_wrapper = SimpleNamespace(enabled=True, ragged_body=object(), replay=lambda **_: None)
    calls = {"n": 0}
    original = adapter._decode_cfm

    def counting(*args, **kwargs):
        calls["n"] += 1
        assert calls["n"] < 8, "row-offset fallback recursed instead of eager-solving"
        return original(*args, **kwargs)

    adapter._decode_cfm = counting
    previous_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(64)
    try:
        equal_x, _, equal_att = adapter._decode_cfm(
            mu, speakers, cond, cnn_cache=None, att_cache=equal_rows, valid_lengths=[2, 2]
        )
        mixed_x, _, mixed_att = adapter._decode_cfm(
            mu, speakers, cond, cnn_cache=None, att_cache=mixed_rows, valid_lengths=[2, 2]
        )
    finally:
        sys.setrecursionlimit(previous_limit)
    assert equal_x.shape[0] == mixed_x.shape[0] == 2
    assert len(equal_att) == len(mixed_att) == 2


def test_tf32_mode_reads_shipped_yaml_key(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import _tf32_mode

    monkeypatch.delenv("MINICPMO_CODE2WAV_TF32", raising=False)
    assert _tf32_mode({}) == "tf32"
    assert _tf32_mode({"token2wav_allow_tf32": False}) == "off"
    assert _tf32_mode({"code2wav_allow_tf32": False}) == "off"
    assert _tf32_mode({"token2wav_allow_tf32": True}) == "tf32"
    assert _tf32_mode({"code2wav_allow_tf32": True}) == "tf32"
    monkeypatch.setenv("MINICPMO_CODE2WAV_TF32", "0")
    assert _tf32_mode({}) == "off"
    monkeypatch.setenv("MINICPMO_CODE2WAV_TF32", "off")
    assert _tf32_mode({}) == "off"
    monkeypatch.setenv("MINICPMO_CODE2WAV_TF32", "tf32")
    assert _tf32_mode({}) == "tf32"
    monkeypatch.setenv("MINICPMO_CODE2WAV_TF32", "tf32x3")
    assert _tf32_mode({}) == "tf32"


def test_tf32_mode_null_means_unset_and_typos_raise(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import _tf32_mode

    monkeypatch.delenv("MINICPMO_CODE2WAV_TF32", raising=False)
    # An explicit null means "unset": fall through to the alias, then the default.
    assert _tf32_mode({"token2wav_allow_tf32": None}) == "tf32"
    assert _tf32_mode({"token2wav_allow_tf32": None, "code2wav_allow_tf32": False}) == "off"
    assert _tf32_mode({"token2wav_allow_tf32": "off"}) == "off"
    assert _tf32_mode({"token2wav_allow_tf32": "  TF32  "}) == "tf32"
    with pytest.raises(ValueError, match="allow_tf32"):
        _tf32_mode({"token2wav_allow_tf32": "maybe"})
    with pytest.raises(ValueError, match="allow_tf32"):
        _tf32_mode({"token2wav_allow_tf32": 2})
    monkeypatch.setenv("MINICPMO_CODE2WAV_TF32", "maybe")
    with pytest.raises(ValueError, match="allow_tf32"):
        _tf32_mode({})


def _encoder_dispatch_backend(eager, precaptured, dynamic):
    return SimpleNamespace(
        flow=SimpleNamespace(training=False),
        _ensure_relpos_pe=Mock(),
        _encoder_graphs=precaptured,
        _chunk_encoder_graph=dynamic,
        _encoder_position_tables=lambda: ("pe",),
        _encode_chunk_eager=eager,
    )


@torch.inference_mode()
def test_continuation_precedes_dynamic_and_returns_owned_state():
    tokens = torch.ones(2, 4, dtype=torch.long)
    cnn, att = torch.ones(2, 3, 2), torch.ones(1, 2, 1, 4, 2)
    outputs = (torch.ones(2, 8, 3), cnn.clone(), att.clone())
    pre = Mock()
    pre.run.return_value = outputs
    eager, dynamic = Mock(), Mock()
    graph = _encoder_dispatch_backend(eager, pre, dynamic)
    tables = Mock(side_effect=AssertionError("precaptured hit must not build dynamic PE signature"))
    graph._encoder_position_tables = tables
    result = BatchedToken2Wav._encode_chunk(graph, tokens, last_chunk=False, cnn_cache=cnn, att_cache=att)
    eager.assert_not_called()
    dynamic.assert_not_called()
    assert len(pre.run.call_args.args[1]) == len(pre.run.call_args.args[2]) == 2
    for value in outputs:
        value.zero_()
    for value in result:
        assert torch.all(value == 1)
    states = [SimpleNamespace(flow_cache={"conformer_cnn_cache": cnn, "conformer_att_cache": att})]
    borrowed = BatchedToken2Wav._graph_encode(graph, tokens, states)
    assert borrowed is outputs


@torch.inference_mode()
@pytest.mark.parametrize("last_chunk", [False, True])
def test_precapture_miss_or_final_chunk_uses_dynamic(last_chunk):
    pre = Mock()
    pre.run.return_value = None
    dynamic = Mock(return_value=(1, 2, 3))
    graph = _encoder_dispatch_backend(Mock(), pre, dynamic)
    result = BatchedToken2Wav._encode_chunk(
        graph,
        torch.ones(1, 4),
        last_chunk=last_chunk,
        cnn_cache=torch.ones(1, 2, 2),
        att_cache=torch.ones(1, 1, 1, 4, 2),
    )
    assert result == (1, 2, 3)
    assert pre.run.call_count == (0 if last_chunk else 1)
    assert dynamic.call_args.kwargs["position_tables"] == ("pe",)


@pytest.mark.parametrize("training", [False, True])
def test_training_bypasses_both_graphs_and_preserves_gradients(training):
    x = torch.ones(1, 4, requires_grad=True)
    pre, dynamic = Mock(), Mock()
    graph = _encoder_dispatch_backend(lambda tokens, **kw: (tokens.sin(), None, None), pre, dynamic)
    graph.flow.training = training
    BatchedToken2Wav._encode_chunk(graph, x, last_chunk=False, cnn_cache=x, att_cache=x)[0].sum().backward()
    torch.testing.assert_close(x.grad, x.detach().cos())
    pre.run.assert_not_called()
    dynamic.assert_not_called()


@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.parametrize("autocast_enabled", [False, True])
def test_decode_replays_encoder_graph_in_capture_autocast(monkeypatch, ragged, autocast_enabled):
    adapter = BatchedToken2Wav(_FakeToken2Wav())
    adapter.flow.eval()
    _enable_fake_ragged_kernel(adapter)
    prompt = adapter.prepare_prompt("shared", "/fake/prompt.wav")
    states = adapter.setup_batch(prompt, 2)
    # Exercise the decode entry points on CPU with the same context-matching
    # contract as FlowEncoderGraphs.run, without requiring CUDA graph hardware.
    monkeypatch.setattr(
        adapter, "_autocast", lambda device: torch.autocast("cpu", dtype=torch.float16, enabled=autocast_enabled)
    )
    with adapter._autocast(torch.device("cpu")):
        capture_amp = (torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu"))
    encode = adapter._encode_chunk
    replays = []

    def replay(tokens, cnn, att):
        if (torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu")) != capture_amp:
            return None
        replays.append(int(tokens.shape[0]))
        return encode(
            tokens,
            last_chunk=False,
            cnn_cache=torch.cat(cnn, dim=0),
            att_cache=torch.cat(att, dim=1),
            precaptured_checked=True,
        )

    monkeypatch.setattr(adapter, "_encoder_graphs", SimpleNamespace(run=replay))
    monkeypatch.setattr(adapter, "_encode_chunk", Mock(side_effect=AssertionError("unexpected eager fallback")))
    tokens = torch.tensor([[10, 11], [20, 21]])
    with torch.inference_mode():
        if ragged:
            audios, next_states = adapter.decode_ragged_batch(list(tokens), prompt, states, last_chunks=[False, False])
        else:
            audios, next_states = adapter.decode_batch(tokens, prompt, states, last_chunk=False)
    assert replays == [2]
    assert len(audios) == len(next_states) == 2
    assert all(audio.numel() > 0 for audio in audios)


@pytest.mark.parametrize("graph_hit", [True, False])
def test_cfm_padding_mask_is_deferred_until_graph_fallback(monkeypatch, graph_hit):
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.graphs import _build_capture_mask

    adapter = BatchedToken2Wav(_FakeToken2Wav())
    adapter._cfm_graph_bucket_frames = 4
    expected_mask = torch.tensor([True, True, True, False]).expand(2, 4, 4)
    sentinel = (torch.ones(1, 1, 3), None, None)

    def replay(**kwargs):
        assert kwargs["attn_mask"] is None
        assert kwargs["mel_frames"] == 3 and kwargs["pad_frames"] == 1
        mask = _build_capture_mask(
            attn_mask=None,
            batch_size=1,
            query_cap=4,
            offset=0,
            mel_width=4,
            mel_frames=3,
            device=torch.device("cpu"),
        )
        torch.testing.assert_close(mask, expected_mask)
        return sentinel if graph_hit else None

    adapter._whole_euler_graph_wrapper = SimpleNamespace(enabled=True, replay=replay)
    estimator = adapter.flow.decoder.estimator
    original = estimator.blocks_forward_chunk
    masks = []

    def record(inputs, time, mask, *args):
        masks.append(mask.clone())
        return original(inputs, time, mask, *args)

    monkeypatch.setattr(estimator, "blocks_forward_chunk", record)
    result = adapter._decode_cfm(
        torch.ones(1, 1, 3),
        torch.ones(1, 1),
        torch.zeros(1, 1, 3),
        cnn_cache=None,
        att_cache=None,
    )
    if graph_hit:
        assert result is sentinel and not masks
    else:
        assert masks
        for mask in masks:
            torch.testing.assert_close(mask, expected_mask)


@pytest.mark.parametrize("offsets", [None, (2, 2), (1, 3)])
def test_ragged_cfm_mask_preserves_query_and_cache_validity(offsets):
    adapter = BatchedToken2Wav(_FakeToken2Wav())
    adapter.flow.decoder.rand_noise = torch.arange(100, dtype=torch.float32).reshape(1, 1, 100)
    lengths = [3, 1]
    # Per-request rows: ``(n_t, depth, K/V, 2 CFG, heads, frames, head_dim)``.
    cache = None if offsets is None else [torch.zeros(1, 1, 2, 2, 1, n, 1) for n in offsets]
    seen = []

    def replay(**kwargs):
        mask = kwargs["attn_mask"]
        cache_lengths = offsets or (0, 0)
        # Whole-Euler replay receives B noise rows but a 2B CFG mask.
        # The Euler loop duplicates each request's noise for both CFG branches.
        assert kwargs["x"].shape[0] == len(cache_lengths)
        for row, start in enumerate(cache_lengths):
            torch.testing.assert_close(kwargs["x"][row, 0], torch.arange(start, start + 3, dtype=torch.float32))
        expected = torch.zeros(4, 3, 3 + max(cache_lengths), dtype=torch.bool)
        for row in range(4):
            length, cached = lengths[row % 2], cache_lengths[row % 2]
            expected[row, :length, :length] = True
            expected[row, :length, 3 : 3 + cached] = True
        torch.testing.assert_close(mask, expected)
        seen.append(True)
        return kwargs["x"], None, None

    adapter._whole_euler_graph_wrapper = SimpleNamespace(enabled=True, ragged_body=object(), replay=replay)
    adapter._decode_cfm(
        torch.ones(2, 1, 3),
        torch.ones(2, 1),
        torch.zeros(2, 1, 3),
        cnn_cache=None,
        att_cache=cache,
        valid_lengths=lengths,
    )
    assert seen == [True]


def test_eager_ragged_euler_reuses_uploaded_lengths():
    adapter = BatchedToken2Wav(_FakeToken2Wav())
    _enable_fake_ragged_kernel(adapter)
    original = adapter._blocks_forward_chunk_ragged
    seen = []

    def recording(*args):
        seen.append(args[-1])
        return original(*args)

    adapter._blocks_forward_chunk_ragged = recording
    adapter._decode_cfm(
        torch.ones(2, 1, 3),
        torch.ones(2, 1),
        torch.zeros(2, 1, 3),
        cnn_cache=None,
        att_cache=None,
        valid_lengths=[3, 1],
    )
    assert len(seen) == adapter.n_timesteps
    assert all(lengths is seen[0] for lengths in seen)
    torch.testing.assert_close(seen[0], torch.tensor([3, 1, 3, 1]))


def test_estimator_step_preserves_precomputed_time_embedding(monkeypatch):
    adapter = BatchedToken2Wav(_FakeToken2Wav())
    supplied = torch.full((2, 1, 1), 19.0)
    seen = []

    class RecordingGraph:
        def replay(self, estimator_input, time_embedding, cnn_cache, att_cache, cnn_out, att_out, attn_mask=None):
            seen.append(time_embedding)
            return estimator_input[:, :1], cnn_out, att_out

    def unexpected_embedding(*args):
        raise AssertionError("precomputed embedding must not be recomputed")

    monkeypatch.setattr(adapter, "_time_embedding", unexpected_embedding)
    adapter._cfm_graph_wrapper = RecordingGraph()
    adapter._estimator_step(
        adapter.flow.decoder.estimator,
        x=torch.ones((2, 1, 2)),
        mu=torch.ones((2, 1, 2)),
        time=torch.zeros(2),
        speakers=torch.ones((2, 1)),
        cond=torch.zeros((2, 1, 2)),
        cnn_cache=None,
        att_cache=None,
        time_embedding=supplied,
    )
    assert seen[0] is supplied


@pytest.mark.parametrize(("keep_streaming", "keep_segmented"), [(False, False), (False, True), (True, True)])
def test_attention_history_materialization(keep_streaming, keep_segmented):
    dense = torch.arange(8).reshape(4, 2)
    rows = [
        PromptBackedAttCache(dense, (), 4),
        StreamingAttCache(dense, (2, 2)),
        SegmentedAttCache((dense[:1], dense[1:])),
        dense,
    ]
    result = _materialize_att_rows(rows, keep_streaming=keep_streaming, keep_segmented=keep_segmented)
    for source, actual, keep in zip(rows, result, (keep_streaming, keep_streaming, keep_segmented, True), strict=True):
        if keep:
            assert actual is source
        else:
            torch.testing.assert_close(actual, dense)


def test_eager_per_request_history_matches_stacked_history():
    adapter = BatchedToken2Wav(_FakeToken2Wav())
    mu = torch.arange(8, dtype=torch.float32).reshape(2, 1, 4)
    speakers, cond = torch.ones(2, 1), torch.zeros_like(mu)
    _, cnn, previous = adapter._decode_cfm(mu, speakers, cond, cnn_cache=None, att_cache=None)
    # ``previous`` is the split K/V stack ``(n_t, depth, 2, 2B, H, L, d)``:
    # the CFG-stacked batch is dim 3, so a request row pairs the row-th and
    # (2 + row)-th CFG entries along that axis.
    rows = [
        torch.cat((previous[:, :, :, row : row + 1], previous[:, :, :, 2 + row : 3 + row]), dim=3) for row in range(2)
    ]
    expected, expected_cnn, expected_att = adapter._decode_cfm(mu, speakers, cond, cnn_cache=cnn, att_cache=previous)
    actual, actual_cnn, actual_rows = adapter._decode_cfm(
        mu, speakers, cond, cnn_cache=cnn, att_cache=rows, att_keep=(2, 2)
    )
    assert torch.equal(actual, expected)
    assert torch.equal(actual_cnn, expected_cnn)
    trimmed = torch.cat((expected_att[..., :2, :], expected_att[..., -2:, :]), dim=-2)
    assert torch.equal(adapter._stack_estimator_att(actual_rows), trimmed)
    wrapped = [PromptBackedAttCache(rows[0], (), 4), StreamingAttCache(rows[1], (2, 2))]
    replay = adapter._decode_cfm(mu, speakers, cond, cnn_cache=cnn, att_cache=wrapped, att_keep=(2, 2))
    torch.testing.assert_close(replay, (actual, actual_cnn, actual_rows))
    # New row caches are independently owned; updating one cannot corrupt a peer.
    peer = actual_rows[1].clone()
    actual_rows[0].zero_()
    assert torch.equal(actual_rows[1], peer)


@pytest.mark.parametrize("capacity", [0, 1, 8])
def test_grouped_reference_setup_preserves_order_and_ownership(capacity):
    actual = BatchedToken2Wav(_FakeToken2Wav(), setup_cache_size=capacity)
    expected = BatchedToken2Wav(_FakeToken2Wav(), setup_cache_size=capacity)
    features = []
    for i, length in enumerate((2, 3, 2, 2, 3)):
        features.append(
            PromptFeatures(
                (str(i), str(i)),
                torch.full((1, length), 5 + i, dtype=torch.long),
                torch.ones(1, 1),
                torch.ones(1, length + 2, 1) * (i + 1),
            )
        )
    reference = [expected.setup_batch(f, 1)[0] for f in features]
    result = actual.setup_prompts(features, 2)
    for a, b in zip(result, reference, strict=True):
        for field in ("flow_cache", "hift_cache"):
            for key, x in getattr(a, field).items():
                torch.testing.assert_close(x, getattr(b, field)[key], rtol=0, atol=0)
    assert actual.flow.encoder.calls == [2, 1, 2], actual.flow.encoder.calls
    calls = len(actual.flow.encoder.calls)
    if capacity == 8:
        retained = actual.setup_prompts(features, 2)
        assert len(actual.flow.encoder.calls) == calls
        assert all(a is b for a, b in zip(retained, result, strict=True))
    before = result[2].flow_cache["estimator_att_cache"].clone()
    result[0].flow_cache["estimator_att_cache"].fill_(123)
    torch.testing.assert_close(result[2].flow_cache["estimator_att_cache"], before, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA prompt history")
def test_active_prompt_setup_expires_with_the_last_request_prefix():
    import gc
    import weakref

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.graphs import PromptBackedAttCache
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2WavState

    adapter = BatchedToken2Wav(_FakeToken2Wav(), setup_cache_size=1)
    prompt = torch.ones(1, 1, 1, 1, 1, 4, 1, device="cuda")
    base = BatchedToken2WavState({"estimator_att_cache": prompt}, {})
    key = (("voice-a", "/a.wav"), 0)
    adapter._remember_setup(key, base, prompt.device)
    history = PromptBackedAttCache.prepend(prompt, prompt[..., :1, :])
    request = BatchedToken2WavState({"estimator_att_cache": history}, {}, base.origin_for_history(history))
    other = BatchedToken2WavState({"estimator_att_cache": prompt.clone()}, {})
    adapter._remember_setup((("voice-b", "/b.wav"), 0), other, prompt.device)
    assert len(adapter._setup_cache) == 1 and key not in adapter._setup_cache
    assert adapter._ready_setup(key) is base
    assert request.origin_for_history(history) is base
    assert request.origin_for_history(other.flow_cache["estimator_att_cache"]) is None
    assert adapter._ready_setup((key[0], 16)) is None
    held = weakref.ref(base)
    del base, request
    gc.collect()
    assert held() is None and adapter._ready_setup(key) is None
    assert len(adapter._setup_cache) == 1


@pytest.mark.parametrize("lengths", [(5, 5, 5), (5, 2, 4)])
def test_pad_hidden_rows_preserves_request_order_and_owns_output(lengths):
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import _pad_hidden_rows

    rows = [torch.full((1, length, 8), float(index + 1)) for index, length in enumerate(lengths)]
    out = _pad_hidden_rows(rows, list(lengths))
    expected = torch.nn.utils.rnn.pad_sequence([row[0] for row in rows], batch_first=True)
    for row in rows:
        row.zero_()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("suffix", [0, -2, 25, True])
def test_flow_cache_suffix_rejects_invalid_upsampled_lengths(suffix):
    with pytest.raises(ValueError, match="positive even"):
        BatchedToken2Wav(_FakeToken2Wav(), connector_config={"flow_cache_suffix_frames": suffix})


def test_flow_cache_suffix_retains_both_sides_of_each_row():
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import _trim_streaming_cache

    cache = torch.arange(2 * 20).reshape(2, 20, 1)
    output = _trim_streaming_cache(cache, prompt_len=6, suffix=4)
    torch.testing.assert_close(output, torch.cat((cache[:, :6], cache[:, -4:]), dim=1))
    assert _trim_streaming_cache(cache, prompt_len=18, suffix=4) is cache


@pytest.mark.parametrize("ragged", [False, True])
def test_conformer_continuation_retains_prompt_and_latest_history_at_both_rates(ragged):
    adapter = BatchedToken2Wav(_FakeToken2Wav(), connector_config={"flow_cache_suffix_frames": 4})
    _enable_fake_ragged_kernel(adapter)
    encoder = adapter.flow.encoder
    encoder.encoders = (object(),)
    encoder.pre_lookahead_layer = SimpleNamespace(pre_lookahead_len=3)

    def forward_chunk(xs, last_chunk=False, cnn_cache=None, att_cache=None):
        current = xs if last_chunk else xs[:, :-3]
        low = current[None, :, None]
        high = low.repeat_interleave(2, dim=-2)
        if att_cache is not None:
            low = torch.cat((att_cache[:1, ..., : att_cache.size(-2) // 2, :], low), dim=-2)
            high = torch.cat((att_cache[1:], high), dim=-2)
        packed = torch.cat((low.repeat(1, 1, 1, 2, 1), high))
        return current.repeat_interleave(2, dim=1), xs[:, :1].transpose(1, 2).contiguous(), packed

    encoder.forward_chunk = forward_chunk
    prompt = adapter.prepare_prompt("shared", "/fake/prompt.wav")
    states = adapter.setup_batch(prompt, 2)
    for step in range(3):
        starts = (10 + 10 * step, 50 + 10 * step)
        tokens = [torch.arange(starts[0], starts[0] + 5), torch.arange(starts[1], starts[1] + (6 if ragged else 5))]
        if ragged:
            _, states = adapter.decode_ragged_batch(tokens, prompt, states, last_chunks=[False, False])
        else:
            _, states = adapter.decode_batch(torch.stack(tokens), prompt, states, last_chunk=False)
        for row, state in zip(tokens, states, strict=True):
            expected = torch.cat((prompt.speech_tokens.flatten(), row[-5:-3])).float()
            packed = state.flow_cache["conformer_att_cache"][:, 0, 0, :, 0]
            torch.testing.assert_close(packed[0], expected.repeat(2))
            torch.testing.assert_close(packed[1], expected.repeat_interleave(2))


def test_trim_conformer_cache_handles_odd_prompt_and_wrapped_cache():
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.graphs import PromptBackedAttCache
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import _trim_streaming_cache

    adapter = BatchedToken2Wav(_FakeToken2Wav(), connector_config={"flow_cache_suffix_frames": 4})
    adapter.flow.encoder.encoders = (object(),)

    low = torch.arange(7, dtype=torch.float32).reshape(1, 1, 1, 7, 1)
    high = torch.arange(14, dtype=torch.float32).reshape(1, 1, 1, 14, 1)
    packed = torch.cat((low.repeat(1, 1, 1, 2, 1), high), dim=0)

    trimmed = adapter._trim_conformer_cache(packed, prompt_len=5)
    assert trimmed.shape[-2] == 10
    expected_low = torch.tensor([0.0, 1.0, 2.0, 5.0, 6.0])
    expected_high = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 11.0, 12.0, 13.0])
    torch.testing.assert_close(trimmed[0, 0, 0, :, 0], expected_low.repeat(2))
    torch.testing.assert_close(trimmed[1, 0, 0, :, 0], expected_high)

    odd_frames = torch.arange(2 * 13, dtype=torch.float32).reshape(2, 1, 1, 13, 1)
    trimmed_odd = adapter._trim_conformer_cache(odd_frames, prompt_len=5)
    torch.testing.assert_close(trimmed_odd, torch.cat((odd_frames[..., :6, :], odd_frames[..., -4:, :]), dim=-2))

    prompt = torch.arange(6, dtype=torch.float32).reshape(1, 1, 1, 1, 1, 6, 1)
    tail = torch.arange(6, 14, dtype=torch.float32).reshape(1, 1, 1, 1, 1, 8, 1)
    wrapped = PromptBackedAttCache.prepend(prompt, tail)
    trimmed_wrapped = adapter._trim_conformer_cache(wrapped, prompt_len=6)
    torch.testing.assert_close(trimmed_wrapped, _trim_streaming_cache(wrapped, prompt_len=6, suffix=4))
