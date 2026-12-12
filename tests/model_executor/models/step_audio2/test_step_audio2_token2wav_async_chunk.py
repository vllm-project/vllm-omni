# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

# Token2Wav imports the optional `step-audio2` extras (flashcosyvoice / s3tokenizer
# / hyperpyyaml) at module load. Skip instead of erroring at collection time on CI
# images that do not install them (e.g. the CPU core_model runner); a genuine
# import error (e.g. vLLM API drift) still surfaces. See
# examples/offline_inference/step_audio2/README.md.
try:
    from vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav import (
        StepAudio2Token2WavForConditionalGeneration,
    )
except ModuleNotFoundError as exc:
    pytest.skip(
        f"Step-Audio2 Token2Wav extras not installed ({exc.name})",
        allow_module_level=True,
    )

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _DummyModelConfig:
    def __init__(self) -> None:
        self.hf_config = SimpleNamespace(
            token2wav_path="/tmp/fake-token2wav",
            token2wav_float16=False,
        )
        self.model = "/tmp/fake-model"

    def get_hidden_size(self) -> int:
        return 8


def _build_model() -> StepAudio2Token2WavForConditionalGeneration:
    vllm_config = SimpleNamespace(
        model_config=_DummyModelConfig(),
        device_config=SimpleNamespace(device="cpu"),
    )
    return StepAudio2Token2WavForConditionalGeneration(vllm_config=vllm_config)


def test_step_audio2_token2wav_sync_path_not_misdetected_by_empty_runtime_info(monkeypatch):
    model = _build_model()

    monkeypatch.setattr("os.path.exists", lambda _: True)
    monkeypatch.setattr(
        model.token2wav,
        "forward",
        lambda *args, **kwargs: torch.zeros(1, 16, dtype=torch.float32),
    )

    out = model.forward(
        input_ids=torch.tensor([1, 2, 3]),
        positions=torch.tensor([0, 1, 2]),
        runtime_additional_information=[{}],
    )

    audio = out.multimodal_outputs["model_outputs"]
    # sync path returns the full waveform wrapped in a single-element list,
    # same contract as the async-chunk path (see tests below)
    assert isinstance(audio, list)
    assert len(audio) == 1
    assert isinstance(audio[0], torch.Tensor)
    assert model._stream_states == []


def test_step_audio2_token2wav_async_chunk_batch_guard():
    model = _build_model()

    with pytest.raises(RuntimeError, match="requires request_ids"):
        model._forward_async_chunk(
            input_ids=torch.tensor([1, 2, 3, 4]),
            runtime_additional_information=[
                {"meta": {"left_context_size": 0}},
                {"meta": {"left_context_size": 1}},
            ],
        )


def test_step_audio2_token2wav_async_chunk_multi_request_batch(monkeypatch):
    model = _build_model()
    assert model.requires_request_ids is True

    monkeypatch.setattr("os.path.exists", lambda _: True)
    setup_ids = []
    reset_states = []

    def _setup_stream_for(prompt_wav, state):
        setup_ids.append(id(state))
        state.setup_done = True
        state.stream_cache = {}
        state.hift_cache_dict = {
            "mel": torch.zeros(1, 1, 0),
            "source": torch.zeros(1, 1, 0),
            "speech": torch.zeros(1, 0),
        }

    batch_calls = []

    def _stream_chunks_batch_for(batch_items, *, use_batched_cfm=True):
        batch_calls.append((len(batch_items), use_batched_cfm, [tok.tolist() for tok, _, _, _ in batch_items]))
        return [
            torch.tensor([1.0, 2.0], dtype=torch.float32),
            torch.tensor([3.0, 4.0], dtype=torch.float32),
        ]

    def _reset_stream_for(state):
        reset_states.append(id(state))
        state.setup_done = False
        state.finished = True
        state.stream_cache = None
        state.hift_cache_dict = {}

    monkeypatch.setattr(model.token2wav, "setup_stream_for", _setup_stream_for)
    monkeypatch.setattr(model.token2wav, "stream_chunks_batch_for", _stream_chunks_batch_for)
    monkeypatch.setattr(model.token2wav, "reset_stream_for", _reset_stream_for)

    out = model.forward(
        input_ids=torch.tensor([10, 11, 20, 21, 22]),
        positions=torch.tensor([0, 1, 0, 1, 2]),
        runtime_additional_information=[
            {"meta": {"left_context_size": 0}},
            {"meta": {"left_context_size": 1}},
        ],
        request_ids=["req-a", "req-b"],
        seq_token_counts=[2, 3],
    )

    audio_list = out.multimodal_outputs["model_outputs"]
    assert len(audio_list) == 2
    assert torch.allclose(audio_list[0], torch.tensor([1.0, 2.0]))
    assert torch.allclose(audio_list[1], torch.tensor([3.0, 4.0]))
    assert batch_calls == [(2, True, [[10, 11], [20, 21, 22]])]
    assert len(setup_ids) == 2
    assert len(reset_states) == 1
    assert model._stream_states_by_req["req-a"].finished is False
    assert model._stream_states_by_req["req-b"].finished is True


def test_trt_dit_estimator_adapter_dispatch_and_fallback(monkeypatch):
    from vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav import _TrtDiTEstimatorAdapter

    class _FakeTorchEstimator(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.out_channels = 80
            self.chunk_calls = 0
            self.fwd_calls = 0

        def forward_chunk(self, x, mu, t, spks, cond, cnn_cache=None, att_cache=None):
            self.chunk_calls += 1
            return x + 1.0, torch.zeros(1, x.shape[0], 4, 2), torch.zeros(1, x.shape[0], 2, x.shape[2], 4)

        def forward(self, x, mask, mu, t, spks=None, cond=None):
            self.fwd_calls += 1
            return x + 2.0

    class _FakeStepper:
        max_batch = 4
        max_len = 64
        max_cache_len = 32

        def __init__(self):
            self.calls = 0

        def step(self, *, x, mu, t, spks, cond, cnn_cache, att_cache):
            self.calls += 1
            return (
                (x + 10.0).to(torch.float16),
                torch.ones(1, x.shape[0], 4, 2),
                torch.ones(1, x.shape[0], 2, x.shape[2], 4),
            )

    torch_est = _FakeTorchEstimator()
    stepper = _FakeStepper()
    adapter = _TrtDiTEstimatorAdapter(torch_est, stepper)
    assert adapter.out_channels == 80

    x = torch.zeros(2, 80, 16, dtype=torch.float32)
    mu = torch.zeros(2, 80, 16, dtype=torch.float32)
    t = torch.zeros(2, dtype=torch.float32)
    spks = torch.zeros(2, 80, dtype=torch.float32)
    cond = torch.zeros(2, 80, 16, dtype=torch.float32)

    out, _, _ = adapter.forward_chunk(x, mu, t, spks, cond)
    assert stepper.calls == 1
    assert torch_est.chunk_calls == 0
    assert out.dtype == torch.float32
    assert torch.allclose(out, torch.full_like(x, 10.0))

    x_big = torch.zeros(6, 80, 16, dtype=torch.float32)
    out_fb, _, _ = adapter.forward_chunk(x_big, x_big, torch.zeros(6), torch.zeros(6, 80), x_big)
    assert torch_est.chunk_calls == 1
    assert torch.allclose(out_fb, torch.ones_like(x_big))

    min_calls = 0
    orig_min = torch.Tensor.min

    def _counting_min(self, *args, **kwargs):
        nonlocal min_calls
        min_calls += 1
        return orig_min(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "min", _counting_min)

    mask_ones = torch.ones(2, 1, 16)
    for _ in range(3):
        out_ns = adapter.forward(x, mask_ones, mu, t, spks=spks, cond=cond)
    assert min_calls == 1
    assert stepper.calls == 4
    assert torch.allclose(out_ns, torch.full_like(x, 10.0))

    # In-place mutation invalidates cached mask check via _version.
    mask_ones[:, :, -1] = 0
    out_ns_mut = adapter.forward(x, mask_ones, mu, t, spks=spks, cond=cond)
    assert min_calls == 2
    assert torch_est.fwd_calls == 1
    assert torch.allclose(out_ns_mut, torch.full_like(x, 2.0))

    mask_partial = torch.ones(2, 1, 16)
    mask_partial[:, :, -1] = 0
    out_ns_fb = adapter.forward(x, mask_partial, mu, t, spks=spks, cond=cond)
    assert min_calls == 3
    assert torch_est.fwd_calls == 2
    assert torch.allclose(out_ns_fb, torch.full_like(x, 2.0))


def test_p0_cuda_config_defaults_and_env_overrides(monkeypatch):
    from vllm_omni.model_executor.models.step_audio2 import step_audio2_token2wav as mod

    fake_platform = SimpleNamespace(is_cuda=lambda: True, is_npu=lambda: False)
    monkeypatch.setattr("vllm_omni.platforms.current_omni_platform", fake_platform)

    trt_dit_calls = 0
    device_spk_calls: list[bool] = []

    def _fake_enable_trt_dit(self, **kwargs):
        nonlocal trt_dit_calls
        trt_dit_calls += 1
        self._trt_dit_config = kwargs

    def _fake_enable_device_spk(self, *, use_trt: bool = True):
        device_spk_calls.append(use_trt)

    monkeypatch.setattr(mod.StepAudio2Token2WavCore, "enable_trt_dit", _fake_enable_trt_dit)
    monkeypatch.setattr(mod.StepAudio2Token2WavCore, "enable_device_spk_embedding", _fake_enable_device_spk)

    cfg_fp16 = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(token2wav_path="/tmp/fake-token2wav"),
            model="/tmp/fake-model",
            dtype=torch.float16,
        ),
        device_config=SimpleNamespace(device="cuda:0"),
    )
    m_fp16 = StepAudio2Token2WavForConditionalGeneration(vllm_config=cfg_fp16)
    assert m_fp16.token2wav.float16 is True
    assert trt_dit_calls == 0
    assert device_spk_calls == []

    cfg_bf16 = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(token2wav_path="/tmp/fake-token2wav"),
            model="/tmp/fake-model",
            dtype=torch.bfloat16,
        ),
        device_config=SimpleNamespace(device="cuda:0"),
    )
    assert StepAudio2Token2WavForConditionalGeneration(vllm_config=cfg_bf16).token2wav.float16 is False

    cfg_no_dtype = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(token2wav_path="/tmp/fake-token2wav"),
            model="/tmp/fake-model",
        ),
        device_config=SimpleNamespace(device="cuda:0"),
    )
    assert StepAudio2Token2WavForConditionalGeneration(vllm_config=cfg_no_dtype).token2wav.float16 is False

    monkeypatch.setattr(
        "vllm_omni.platforms.current_omni_platform", SimpleNamespace(is_cuda=lambda: False, is_npu=lambda: False)
    )
    cfg_cpu = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(token2wav_path="/tmp/fake-token2wav"),
            model="/tmp/fake-model",
            dtype=torch.float16,
        ),
        device_config=SimpleNamespace(device="cpu"),
    )
    assert StepAudio2Token2WavForConditionalGeneration(vllm_config=cfg_cpu).token2wav.float16 is False
    monkeypatch.setattr("vllm_omni.platforms.current_omni_platform", fake_platform)

    cfg_hf_override = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(token2wav_path="/tmp/fake-token2wav", token2wav_float16=True),
            model="/tmp/fake-model",
            dtype=torch.float32,
        ),
        device_config=SimpleNamespace(device="cuda:0"),
    )
    assert StepAudio2Token2WavForConditionalGeneration(vllm_config=cfg_hf_override).token2wav.float16 is True

    monkeypatch.setenv("STEP_AUDIO2_TOKEN2WAV_TRT", "1")
    monkeypatch.setenv("STEP_AUDIO2_TOKEN2WAV_TRT_DTYPE", "float32")
    monkeypatch.setenv("STEP_AUDIO2_TOKEN2WAV_FLOAT16", "0")
    monkeypatch.setenv("STEP_AUDIO2_TOKEN2WAV_BATCHED_CFM", "0")
    m_trt_default_spk = StepAudio2Token2WavForConditionalGeneration(vllm_config=cfg_fp16)
    assert m_trt_default_spk.token2wav.float16 is False
    assert m_trt_default_spk._use_batched_cfm is False
    assert trt_dit_calls == 1
    assert m_trt_default_spk.token2wav._trt_dit_config["dtype"] == torch.float32
    assert device_spk_calls == [True]

    monkeypatch.setenv("STEP_AUDIO2_TOKEN2WAV_DEVICE_SPK", "0")
    m2 = StepAudio2Token2WavForConditionalGeneration(vllm_config=cfg_fp16)
    assert m2.token2wav.float16 is False
    assert m2._use_batched_cfm is False
    assert trt_dit_calls == 2
    assert m2.token2wav._trt_dit_config["dtype"] == torch.float32
    assert device_spk_calls == [True]

    monkeypatch.setenv("STEP_AUDIO2_TOKEN2WAV_FLOAT16", "1")
    m3 = StepAudio2Token2WavForConditionalGeneration(vllm_config=cfg_hf_override)
    assert m3.token2wav.float16 is True
    cfg_fp32_env = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(token2wav_path="/tmp/fake-token2wav"),
            model="/tmp/fake-model",
            dtype=torch.float32,
        ),
        device_config=SimpleNamespace(device="cuda:0"),
    )
    assert StepAudio2Token2WavForConditionalGeneration(vllm_config=cfg_fp32_env).token2wav.float16 is True


def test_step_audio2_token2wav_async_chunk_last_chunk_resets_state(monkeypatch):
    model = _build_model()

    monkeypatch.setattr("os.path.exists", lambda _: True)
    calls = {"setup": 0, "stream": 0, "reset": 0}

    def _setup_stream_for(prompt_wav, state):
        calls["setup"] += 1
        state.setup_done = True
        state.stream_cache = {}
        state.hift_cache_dict = {
            "mel": torch.zeros(1, 1, 0),
            "source": torch.zeros(1, 1, 0),
            "speech": torch.zeros(1, 0),
        }

    def _stream_chunk_for(audio_tokens, prompt_wav, last_chunk, state):
        calls["stream"] += 1
        return torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)

    def _reset_stream_for(state):
        calls["reset"] += 1
        state.setup_done = False
        state.finished = True
        state.stream_cache = None
        state.hift_cache_dict = {}

    monkeypatch.setattr(model.token2wav, "setup_stream_for", _setup_stream_for)
    monkeypatch.setattr(model.token2wav, "stream_chunk_for", _stream_chunk_for)
    monkeypatch.setattr(model.token2wav, "reset_stream_for", _reset_stream_for)

    out = model.forward(
        input_ids=torch.tensor([10, 11, 12]),
        positions=torch.tensor([0, 1, 2]),
        runtime_additional_information=[{"meta": {"left_context_size": 1}}],
    )

    audio_list = out.multimodal_outputs["model_outputs"]
    assert isinstance(audio_list, list)
    assert len(audio_list) == 1
    assert torch.allclose(audio_list[0], torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32))
    assert calls == {"setup": 1, "stream": 1, "reset": 1}


def test_step_audio2_token2wav_routes_non_final_chunk_to_async_forward():
    model = _build_model()
    model._forward_async_chunk = MagicMock()

    model.forward(
        input_ids=torch.tensor([10, 11, 12]),
        positions=torch.tensor([0, 1, 2]),
        runtime_additional_information=[{"meta": {"left_context_size": 0}}],
    )
    model._forward_async_chunk.assert_called_once()


def test_step_audio2_token2wav_async_chunk_empty_eof_returns_zero_chunk():
    model = _build_model()

    out = model._forward_async_chunk(
        input_ids=torch.tensor([], dtype=torch.int64),
        runtime_additional_information=[{"meta": {"left_context_size": 1}}],
    )

    audio_list = out.multimodal_outputs["model_outputs"]
    assert isinstance(audio_list, list)
    assert len(audio_list) == 1
    assert torch.equal(audio_list[0], torch.zeros(1, dtype=torch.float32))
    assert model._stream_states
    assert model._stream_states[0].finished is True


def test_flow_autocast_policy(monkeypatch):
    from contextlib import nullcontext

    from vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav import StepAudio2Token2WavCore

    recorded: list[tuple[str, dict]] = []

    def _fake_autocast(device_type, **kwargs):
        recorded.append((device_type, kwargs))
        return ("AUTOCAST", device_type, kwargs)

    monkeypatch.setattr("torch.amp.autocast", _fake_autocast)

    for fp16 in (False, True):
        core_cpu = StepAudio2Token2WavCore("/tmp/fake-token2wav", float16=fp16, device="cpu")
        assert isinstance(core_cpu._flow_autocast(), type(nullcontext()))
    assert recorded == []

    core_cuda_fp32 = StepAudio2Token2WavCore("/tmp/fake-token2wav", float16=False, device="cuda")
    assert core_cuda_fp32._flow_autocast() == ("AUTOCAST", "cuda", {"enabled": False})

    core_cuda_fp16 = StepAudio2Token2WavCore("/tmp/fake-token2wav", float16=True, device="cuda")
    assert core_cuda_fp16._flow_autocast() == ("AUTOCAST", "cuda", {"dtype": torch.float16})


def test_token2wav_core_fp16_flow_to_fp32_hift_contract(monkeypatch):
    from contextlib import contextmanager

    from vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav import (
        StepAudio2Token2WavCore,
        _StreamState,
    )

    core = StepAudio2Token2WavCore("/tmp/fake-token2wav", float16=True, device="cpu")

    autocast_entries = 0

    @contextmanager
    def _spy_autocast():
        nonlocal autocast_entries
        autocast_entries += 1
        yield

    monkeypatch.setattr(core, "_flow_autocast", _spy_autocast)

    hift_input_dtypes: list[torch.dtype] = []

    class _FakeEstimator:
        out_channels = 80

        def forward_chunk(self, x, mu, t, spks, cond, cnn_cache=None, att_cache=None):
            b = x.shape[0]
            t_len = x.shape[2]
            return (
                torch.zeros(b, 80, t_len, dtype=torch.float16),
                torch.zeros(1, b, 4, 2, dtype=torch.float16),
                torch.zeros(1, b, 2, t_len, 4, dtype=torch.float16),
            )

    class _FakeDecoder:
        inference_cfg_rate = 0.7
        t_scheduler = "cosine"
        rand_noise = torch.zeros(1, 80, 64, dtype=torch.float16)
        estimator = _FakeEstimator()

    class _FakeEncoder:
        def forward_chunk(self, xs, last_chunk=False, cnn_cache=None, att_cache=None):
            t_len = xs.shape[1] * 2
            return (
                torch.zeros(1, t_len, 80, dtype=torch.float16),
                torch.zeros(1, 1, 4, 2, dtype=torch.float16),
                torch.zeros(1, 1, 2, t_len, 4, dtype=torch.float16),
            )

    class _FakeFlow:
        def __init__(self):
            self.decoder = _FakeDecoder()
            self.encoder = _FakeEncoder()
            self.spk_embed_affine_layer = lambda s: s.to(torch.float16)
            self.input_embedding = lambda tok: torch.zeros(tok.shape[0], tok.shape[1], 80, dtype=torch.float16)
            self.encoder_proj = lambda h: h

        def inference(self, *args, **kwargs):
            return torch.zeros(1, 80, 6, dtype=torch.float16)

        def setup_cache(self, prompt_tokens, prompt_mels, spk_emb, n_timesteps=10):
            return {
                "conformer_cnn_cache": torch.zeros(1, 1, 4, 2, dtype=torch.float16),
                "conformer_att_cache": torch.zeros(1, 1, 2, 4, 4, dtype=torch.float16),
                "estimator_cnn_cache": torch.zeros(n_timesteps, 1, 2, 4, 2, dtype=torch.float16),
                "estimator_att_cache": torch.zeros(n_timesteps, 1, 2, 2, 4, 4, dtype=torch.float16),
            }

        def inference_chunk(self, token, spk, cache, last_chunk=False, n_timesteps=10):
            t_len = token.shape[1] * 2
            return torch.zeros(1, 80, t_len, dtype=torch.float16), cache

    class _FakeHiFT:
        def inference(self, speech_feat, cache_source=None):
            hift_input_dtypes.append(speech_feat.dtype)
            assert speech_feat.dtype == torch.float32
            samples = speech_feat.shape[2] * 480
            return torch.zeros(1, samples, dtype=torch.float32), torch.zeros(1, 1, samples, dtype=torch.float32)

    core._flow = _FakeFlow()
    core._hift = _FakeHiFT()
    core._models_loaded = True
    prompt_wav = "fake_prompt.wav"
    core.cache[prompt_wav] = (
        torch.zeros(1, 4, dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.zeros(1, 192, dtype=torch.float32),
        torch.zeros(1, 8, 80, dtype=torch.float32),
        torch.tensor([8], dtype=torch.int32),
    )

    wav = core.forward([1, 2, 3], prompt_wav, return_bytes=False)
    assert wav.dtype == torch.float32
    assert autocast_entries == 1

    state = _StreamState()
    core.setup_stream_for(prompt_wav, state)
    assert state.setup_done is True
    assert autocast_entries == 2

    chunk_wav = core.stream_chunk_for([4, 5, 6, 7, 8], prompt_wav, last_chunk=False, state=state)
    assert chunk_wav.dtype == torch.float32
    assert autocast_entries == 3

    state.hift_cache_dict["mel"] = state.hift_cache_dict["mel"].to(torch.float16)
    chunk_wav2 = core.stream_chunk_for([7, 8, 9, 10, 11], prompt_wav, last_chunk=True, state=state)
    assert chunk_wav2.dtype == torch.float32
    assert autocast_entries == 4

    s1, s2 = _StreamState(), _StreamState()
    core.setup_stream_for(prompt_wav, s1)
    core.setup_stream_for(prompt_wav, s2)
    assert autocast_entries == 6
    batch_wavs = core.stream_chunks_batch_for(
        [
            ([10, 11, 12, 13, 14], prompt_wav, False, s1),
            ([20, 21, 22, 23, 24], prompt_wav, True, s2),
        ],
        use_batched_cfm=True,
    )
    assert len(batch_wavs) == 2
    assert all(w.dtype == torch.float32 for w in batch_wavs)
    assert autocast_entries == 7
    assert hift_input_dtypes == [torch.float32] * 5


def test_step_audio2_token2wav_on_requests_finished_cleans_cancelled_stream(monkeypatch):
    model = _build_model()
    monkeypatch.setattr("os.path.exists", lambda _: True)

    def _setup_stream_for(prompt_wav, state):
        state.setup_done = True
        state.stream_cache = {"flow_cache": torch.ones(1, 4)}
        state.hift_cache_dict = {"mel": torch.ones(1, 80, 4)}

    def _stream_chunk_for(audio_tokens, *, prompt_wav, last_chunk, state):
        return torch.full((4,), float(audio_tokens[0].item()), dtype=torch.float32)

    monkeypatch.setattr(model.token2wav, "setup_stream_for", _setup_stream_for)
    monkeypatch.setattr(model.token2wav, "stream_chunk_for", _stream_chunk_for)

    out_a = model.forward(
        input_ids=torch.tensor([10, 11]),
        positions=torch.tensor([0, 1]),
        runtime_additional_information=[{"meta": {"left_context_size": 0}}],
        request_ids=["req-cancelled"],
        seq_token_counts=[2],
    )
    assert torch.allclose(out_a.multimodal_outputs["model_outputs"][0], torch.full((4,), 10.0))
    assert "req-cancelled" in model._stream_states_by_req
    cancelled_state = model._stream_states_by_req["req-cancelled"]
    assert cancelled_state.finished is False
    assert cancelled_state.stream_cache is not None

    model.on_requests_finished({"req-cancelled"})
    assert "req-cancelled" not in model._stream_states_by_req
    assert cancelled_state.stream_cache is None
    assert cancelled_state.hift_cache_dict == {}
    assert cancelled_state.finished is True

    out_b = model.forward(
        input_ids=torch.tensor([20, 21]),
        positions=torch.tensor([0, 1]),
        runtime_additional_information=[{"meta": {"left_context_size": 1}}],
        request_ids=["req-next"],
        seq_token_counts=[2],
    )
    assert torch.allclose(out_b.multimodal_outputs["model_outputs"][0], torch.full((4,), 20.0))
    assert model._stream_states_by_req["req-next"].finished is True
    model.on_requests_finished({"req-next"})
    assert model._stream_states_by_req == {}
