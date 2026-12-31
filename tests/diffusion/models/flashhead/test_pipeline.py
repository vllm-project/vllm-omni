# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
import torch
from PIL import Image

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.io_support import get_diffusion_output_type, supports_audio_output, supports_multimodal_input
from vllm_omni.diffusion.models.flashhead import pipeline_flashhead as fh
from vllm_omni.diffusion.models.flashhead.conditioning import CHUNK_SAMPLES, CONTEXT_SAMPLES, SAMPLE_RATE
from vllm_omni.diffusion.registry import DiffusionModelRegistry, get_diffusion_pre_process_func
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.input_batch import InputBatch
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackDecoder, OmniMsgpackEncoder
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _request(samples: int, name: str = "avatar", seed: int = 42) -> OmniDiffusionRequest:
    wave = np.linspace(-1, 1, samples, dtype=np.float32)
    media = {"image": Image.new("RGB", (4, 3)), "audio": (wave, SAMPLE_RATE)}
    return OmniDiffusionRequest(
        request_id=name,
        prompt={"prompt": "", "multi_modal_data": media},
        sampling_params=OmniDiffusionSamplingParams(seed=seed),
    )


def _state(req: OmniDiffusionRequest) -> StepRequestState:
    return StepRequestState(req.request_id, req.sampling_params, req.prompt)


def test_lite_discovery_and_worker_transport(tmp_path):
    arch = "WanModelAudioProject"
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": arch}))
    (tmp_path / "Model_Lite").mkdir()
    (tmp_path / "Model_Lite" / "config.json").write_text(json.dumps({"dim": 1536}))
    config = OmniDiffusionConfig.from_kwargs(model=str(tmp_path), dtype=torch.bfloat16)
    config.enrich_config()
    assert config.model_class_name == arch
    assert config.tf_model_config.get("dim") == 1536
    assert DiffusionModelRegistry._try_load_model_cls(arch) is fh.FlashHeadLitePipeline
    assert supports_multimodal_input(config) == (True, True)
    assert supports_audio_output(arch)
    assert get_diffusion_output_type(arch) == "video"
    req = get_diffusion_pre_process_func(config)(_request(641))
    sp = req.sampling_params
    assert (sp.width, sp.height, sp.num_inference_steps, sp.fps) == (512, 512, 4, 25)
    expected = req.prompt["multi_modal_data"]["audio"][0]
    req.prompt = OmniMsgpackDecoder().decode(OmniMsgpackEncoder().encode(req.prompt))
    image, wave = fh._media(_state(req))
    assert image.size == (4, 3)
    np.testing.assert_array_equal(wave, expected)


@pytest.mark.parametrize(
    "audio",
    [
        (np.empty(0), SAMPLE_RATE),
        (np.zeros((2, 128)), SAMPLE_RATE),
        (np.array([np.nan]), SAMPLE_RATE),
        (np.array([np.inf]), SAMPLE_RATE),
        (np.ones(32), 8000),
        (torch.tensor([256], dtype=torch.int16), SAMPLE_RATE),
    ],
)
def test_invalid_audio_rejected_before_encoding(audio):
    req = _request(1)
    req.prompt["multi_modal_data"]["audio"] = audio
    with pytest.raises(OmniClientError):
        fh._media(_state(req))


def test_incomplete_component_fails_explicitly():
    with pytest.raises(ValueError, match="missing_keys.*conv_in"):
        fh._check_load("VAE_LTX", {"missing_keys": ["conv_in.weight"]})


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"parallel_config": {"ring_degree": 2}}, "pure Ulysses"),
        ({"parallel_config": {"ulysses_degree": 3}}, "degree must divide"),
        ({"step_execution": True}, "streaming_output"),
        ({"cache_backend": "cache_dit", "max_num_seqs": 2}, "max_num_seqs=1"),
        ({"cache_backend": "tea_cache"}, "only the cache_dit"),
    ],
)
def test_incompatible_deployment_fails_before_weight_loading(options, error):
    config = OmniDiffusionConfig.from_kwargs(**options)
    with pytest.raises(ValueError, match=error):
        fh.FlashHeadLitePipeline(od_config=config)


def test_vae_pixel_norm_matches_lite_bfloat16_arithmetic():
    vae = torch.nn.Sequential(fh.RMSNorm(4, eps=1e-8, elementwise_affine=False))
    fh._use_lite_pixel_norm(vae)
    sample = torch.tensor([[0.013, -2.5, 0.1, 0.7], [0, 0, 0, 0]], dtype=torch.bfloat16)
    expected = sample / torch.sqrt(torch.mean(sample**2, dim=-1, keepdim=True) + 1e-8)
    torch.testing.assert_close(vae(sample), expected, atol=0, rtol=0)
    fp16 = torch.tensor([[512.0, -512.0, 512.0, -512.0], [0, 0, 0, 0]], dtype=torch.float16)
    torch.testing.assert_close(vae(fp16), fp16.sign())
    with pytest.raises(ValueError, match="non-affine"):
        fh._use_lite_pixel_norm(torch.nn.Sequential(fh.RMSNorm(4, eps=1e-8, elementwise_affine=True)))


def test_uploaded_audio_becomes_mono_waveform_for_whole_video(tmp_path):
    clip = tmp_path / "input.wav"
    sf.write(clip, np.full((800, 2), 0.5, dtype=np.float32), 8000)
    req = _request(1)
    req.prompt["multi_modal_data"]["audio"] = str(clip)
    preprocess = fh.get_flashhead_pre_process_func(OmniDiffusionConfig.from_kwargs())
    req = preprocess(req)
    _, wave = fh._media(_state(req))
    assert wave.shape == (1600,)
    assert not req.use_step_execution
    np.testing.assert_allclose(wave[200:-200], 0.5, atol=1e-3)
    req.prompt["multi_modal_data"]["audio"] = str(tmp_path / "missing.wav")
    with pytest.raises(OmniClientError, match="decodable"):
        preprocess(req)


@pytest.fixture
def pipeline(monkeypatch):
    pipe = fh.FlashHeadLitePipeline.__new__(fh.FlashHeadLitePipeline)
    torch.nn.Module.__init__(pipe)
    pipe.device = torch.device("cpu")
    pipe.register_buffer("schedule", torch.tensor([1000.0, 937.5, 833.3333, 625.0, 0.0]))
    pipe.wav2vec = pipe.feature_extractor = None
    pipe.vae = Mock(
        latents_mean=torch.zeros(3),
        latents_std=torch.ones(3),
        decode=lambda z: Mock(sample=z.repeat_interleave(8, dim=2)[:, :, :33]),
    )

    def encode(frames, generator):
        return torch.randn((1, 3, 1 + (frames.shape[2] - 1) // 8, 1, 1), generator=generator)

    pipe._encode = encode
    pipe.transformer = Mock(side_effect=lambda x, t, audio, ref: (x - ref) * 0.125 + audio)
    pipe.transformer.prepare_audio.side_effect = lambda audio, ref: audio
    monkeypatch.setattr(fh, "prepare_portraits", lambda *_args, **_kw: torch.ones(1, 3, 1, 1, 1))
    monkeypatch.setattr(fh, "portrait_color_stats", lambda _: ())
    monkeypatch.setattr(fh, "match_colors", lambda video: video)
    monkeypatch.setattr(
        fh,
        "encode_audio",
        lambda wave, *_args, **_kw: torch.from_numpy(wave[:, -CHUNK_SAMPLES]).view(-1, 1, 1, 1, 1),
    )
    return pipe


def _step(pipe, *states):
    batch = InputBatch.make_batch(states)
    assert pipe.denoise_step(batch, states=states) == {s.request_id: None for s in states}
    chunks = [pipe.post_decode(s) for s in states]
    for state in states:
        if not state.request_denoise_completed:
            pipe.prepare_next_chunk(state)
    return chunks


def test_partial_window_keeps_original_audio_and_causal_context(pipeline):
    req = _request(CHUNK_SAMPLES + 641)
    wave = req.prompt["multi_modal_data"]["audio"][0]
    state = pipeline.prepare_encode(_state(req))
    avatar = state.extra["avatar"]
    first = avatar.context(0)
    assert len(first) == CONTEXT_SAMPLES
    assert not first[:-CHUNK_SAMPLES].any()
    np.testing.assert_array_equal(first[-CHUNK_SAMPLES:], wave[:CHUNK_SAMPLES])
    second = avatar.context(1)
    assert not second[-CHUNK_SAMPLES + 641 :].any()
    np.testing.assert_array_equal(second[-2 * CHUNK_SAMPLES : -CHUNK_SAMPLES + 641], wave)
    head, tail = _step(pipeline, state)[0], _step(pipeline, state)[0]
    assert (head.chunk_index, head.finished, tail.chunk_index, tail.finished) == (0, False, 1, True)
    video, audio = [np.concatenate([out.output["payload"][key] for out in (head, tail)]) for key in ("video", "audio")]
    assert video.shape == (26, 1, 1, 3)
    np.testing.assert_array_equal(audio[:, 0], wave)
    assert tail.output["metadata"] == {"video": {"fps": 25}, "audio": {"sample_rate": SAMPLE_RATE}}
    full = pipeline(DiffusionRequestBatch(requests=[_request(len(wave))]))
    np.testing.assert_array_equal(full.output["payload"]["video"], video)


def test_cancel_and_join_preserve_noise_and_motion_history(pipeline):
    samples = CHUNK_SAMPLES * 3
    a = pipeline.prepare_encode(_state(_request(samples, "a")))
    b = pipeline.prepare_encode(_state(_request(samples, "b", seed=3)))
    first, _ = _step(pipeline, a, b)
    del b
    c = pipeline.prepare_encode(_state(_request(CHUNK_SAMPLES, "c")))
    assert a.extra["avatar"].motion.size(2) == 2 and c.extra["avatar"].motion.size(2) == 1
    restarted, middle = _step(pipeline, c, a)
    assert restarted.finished and not middle.finished
    np.testing.assert_array_equal(first.output["payload"]["video"], restarted.output["payload"]["video"])
    last = _step(pipeline, a)[0]
    combined = np.concatenate([out.output["payload"]["video"] for out in (first, middle, last)])
    isolated = pipeline(DiffusionRequestBatch(requests=[_request(samples)]))
    np.testing.assert_array_equal(combined, isolated.output["payload"]["video"])


def test_audio_projection_and_cache_refresh_are_scoped_to_one_chunk(pipeline):
    pipeline._cache_dit_refresh_for_schedule = Mock()
    state = pipeline.prepare_encode(_state(_request(CHUNK_SAMPLES + 1)))
    for chunk, size in enumerate((24, 1), 1):
        output = _step(pipeline, state)[0]
        assert len(output.output["payload"]["video"]) == size
        assert pipeline.transformer.call_count == chunk * 4
        assert pipeline.transformer.prepare_audio.call_count == chunk
        assert pipeline._cache_dit_refresh_for_schedule.call_count == chunk
        _, schedule = pipeline._cache_dit_refresh_for_schedule.call_args.args
        torch.testing.assert_close(schedule, pipeline.schedule[:-1])
    pipeline.release_step_request(state)
    pipeline.release_step_request(state)
    assert "avatar" not in state.extra
    assert pipeline._cache_dit_refresh_for_schedule.call_count == 3


def test_repacked_batch_pairs_each_avatar_with_its_own_reference(pipeline):
    states = [pipeline.prepare_encode(_state(_request(2 * CHUNK_SAMPLES, str(i), i))) for i in range(2)]
    expected = [pipeline.prepare_encode(_state(_request(2 * CHUNK_SAMPLES, str(i), i))) for i in range(2)]
    batch = None
    for order in ([0, 1], [1, 0]):
        batch = InputBatch.make_batch(states, idx_mapping=torch.tensor(order), cached_batch=batch)
        pipeline.denoise_step(batch, states=states)
        for state, single in zip(states, expected, strict=True):
            pipeline.denoise_step(InputBatch.make_batch([single]), states=[single])
            torch.testing.assert_close(state.extra["avatar"].pending, single.extra["avatar"].pending)
            for entry in (state, single):
                if not pipeline.post_decode(entry).finished:
                    pipeline.prepare_next_chunk(entry)


def test_shared_sampling_generator_does_not_couple_requests(pipeline):
    generator = torch.Generator().manual_seed(7)
    original = generator.get_state()
    states = []
    for name in ("left", "right"):
        req = _request(2 * CHUNK_SAMPLES, name)
        req.sampling_params.generator = generator
        states.append(pipeline.prepare_encode(_state(req)))
    for _ in range(2):
        left, right = _step(pipeline, *states)
        np.testing.assert_array_equal(left.output["payload"]["video"], right.output["payload"]["video"])
    torch.testing.assert_close(generator.get_state(), original)


def test_audio_context_rolls_after_eight_seconds(pipeline):
    req = _request(11 * CHUNK_SAMPLES)
    waveform = req.prompt["multi_modal_data"]["audio"][0]
    state = pipeline.prepare_encode(_state(req))
    for i in (8, 9, 10):
        stop = (i + 1) * CHUNK_SAMPLES
        np.testing.assert_array_equal(state.extra["avatar"].context(i), waveform[stop - CONTEXT_SAMPLES : stop])


def test_live_audio_wait_and_rejoin_match_complete_soundtrack(pipeline):
    from vllm_omni.diffusion.interaction.coordinator import InteractionCoordinator

    full = _request(2 * CHUNK_SAMPLES + 641)
    wave, rate = full.prompt["multi_modal_data"]["audio"]
    live = _request(CHUNK_SAMPLES)
    live.sampling_params.extra_args = {"flashhead_live": True}
    live.prompt["multi_modal_data"]["audio"] = (wave[:CHUNK_SAMPLES], rate)
    state = pipeline.prepare_encode(_state(live))
    config = Mock(model_class_name="WanModelAudioProject")
    coordinator = InteractionCoordinator.build(pipeline, config)
    packets = [_step(pipeline, state)[0]]
    assert pipeline.ar_diffusion_step_wait(state) is not None

    def send(seq, samples, eos):
        payload = {"seq": seq, "pcm": samples.astype("<f4").tobytes(), "eos": eos}
        coordinator.enqueue_parts(
            state, parts=[("audio", payload)], event_id=str(seq), received_at=0.0, transition_chunks=None
        )

    with pytest.raises(ValueError, match="ordered"):
        send(2, wave[-641:], True)
    with pytest.raises(ValueError, match="short"):
        send(1, wave[-641:], False)
    send(1, wave[CHUNK_SAMPLES : 2 * CHUNK_SAMPLES], False)
    pipeline.ar_diffusion_resume_step(state, "interaction")
    send(2, wave[-641:], True)
    with pytest.raises(ValueError, match="queued"):
        send(3, wave[-641:], True)
    packets.append(_step(pipeline, state)[0])
    assert pipeline.ar_diffusion_step_wait(state) is None
    packets.append(_step(pipeline, state)[0])
    assert [out.finished for out in packets] == [False, False, True]
    assert state.extra["avatar"].audio.size == CONTEXT_SAMPLES
    expected = pipeline(DiffusionRequestBatch(requests=[full])).output["payload"]
    for key in ("audio", "video"):
        np.testing.assert_array_equal(np.concatenate([out.output["payload"][key] for out in packets]), expected[key])
    pipeline.release_step_request(state)
    assert "audio_stream" not in state.extra
