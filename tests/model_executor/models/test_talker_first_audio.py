# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni.model_executor.models.qwen3_omni.codec_config import (
    FIRST_FRAME_DECODER_VERIFIED_KEY,
    talker_first_audio_enabled,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("env", "extra", "async_chunk", "expected"),
    [
        (None, {}, True, False),
        ("1", {}, True, False),
        (None, {"talker_first_audio": True, "codec_chunk_ramp": [1, 2]}, True, True),
        ("1", {"talker_first_audio": True, "codec_chunk_ramp": [1, 2]}, True, True),
        ("0", {"talker_first_audio": True, "codec_chunk_ramp": [1, 2]}, True, False),
        (None, {"talker_first_audio": False, "codec_chunk_ramp": [1, 2]}, True, False),
        (None, {"talker_first_audio": True, "codec_chunk_ramp": [4, 8]}, True, False),
        (None, {"talker_first_audio": True, "initial_codec_chunk_frames": 1}, True, True),
        (None, {"talker_first_audio": True, "initial_codec_chunk_frames": 4}, True, False),
        (None, {"talker_first_audio": True, "codec_chunk_ramp": [1]}, True, False),
        (None, {"talker_first_audio": True, "codec_chunk_ramp": [1, 2]}, False, False),
    ],
)
def test_talker_first_audio_default_and_conditions(monkeypatch, env, extra, async_chunk, expected):
    # The launcher's codec match marks the Talker spec it verified.
    extra = {**extra, FIRST_FRAME_DECODER_VERIFIED_KEY: True}
    if env is None:
        monkeypatch.delenv("VLLM_OMNI_TALKER_FIRST_AUDIO", raising=False)
    else:
        monkeypatch.setenv("VLLM_OMNI_TALKER_FIRST_AUDIO", env)
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(async_chunk=async_chunk, stage_connector_config={"extra": extra}),
        device_config=SimpleNamespace(device="cuda"),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, distributed_executor_backend=None
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
    )
    assert talker_first_audio_enabled(config) is expected
    for section, field, value in [
        ("device_config", "device", "cpu"),
        ("parallel_config", "tensor_parallel_size", 2),
        ("parallel_config", "pipeline_parallel_size", 2),
        ("parallel_config", "distributed_executor_backend", "mp"),
        ("cache_config", "enable_prefix_caching", True),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(getattr(config, section), field, value)
            assert not talker_first_audio_enabled(config)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: True)
    assert not talker_first_audio_enabled(config)
    with monkeypatch.context() as patch:
        patch.setattr(
            config,
            "additional_config",
            {"codec_fused_snake": True, "codec_time_major_conv": True},
            raising=False,
        )
        assert not talker_first_audio_enabled(config)
    with monkeypatch.context() as patch:
        rocm_extra = {**extra, "codec_fused_snake": True, "codec_time_major_conv": True}
        patch.setattr(config.model_config, "stage_connector_config", {"extra": rocm_extra})
        assert talker_first_audio_enabled(config) is expected
        import vllm.triton_utils as triton_utils

        patch.setattr(triton_utils, "HAS_TRITON", False)
        assert not talker_first_audio_enabled(config)
    monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: False)
    assert not talker_first_audio_enabled(config)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    del config.model_config.stage_connector_config["extra"][FIRST_FRAME_DECODER_VERIFIED_KEY]
    assert not talker_first_audio_enabled(config)


def test_tts_first_audio_stays_disabled_on_rocm(monkeypatch):
    from vllm_omni.model_executor.models.common.talker_first_audio import supports_talker_first_audio
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: True)
    config = SimpleNamespace(
        model_config=SimpleNamespace(async_chunk=True),
        device_config=SimpleNamespace(device="cuda"),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, distributed_executor_backend=None
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
    )
    assert not supports_talker_first_audio(config)
    assert supports_talker_first_audio(config, allow_rocm=True)


@pytest.mark.parametrize("option", [False, True])
def test_tts_requires_connector_opt_in(monkeypatch, option):
    from vllm_omni.model_executor.models.qwen3_tts import first_audio
    from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code_predictor_vllm import (
        Qwen3TTSTalkerCodePredictorForConditionalGenerationVLLM as Predictor,
    )

    monkeypatch.setattr(Predictor, "_stage_connector_extra_config", lambda _: {"talker_first_audio": option})
    monkeypatch.setattr(first_audio, "supports_talker_first_audio", lambda _: True)
    assert first_audio.talker_first_audio_enabled(None) is option
