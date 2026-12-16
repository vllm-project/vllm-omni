# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import sys
import threading
from types import ModuleType
from typing import Any

import pytest
import torch
from pytest_mock import MockerFixture
from test_rollout import fake_pipeline, request
from test_transfer_resolution_contract import pipeline as transfer_pipeline

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.ipc import pack_diffusion_output_shm, unpack_diffusion_output_shm
from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.pipeline_cosmos3_nano_sim_bimanual import (
    ARDiffusionRequestRejectedError,
    Cosmos3NanoSimBimanualPipeline,
)
from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.pipeline_cosmos3_nano_sim_transfer import (
    _TransferConditioning,
)
from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.state_cosmos3_nano_sim_bimanual import (
    Cosmos3NanoSimBimanualSessionState,
)
from vllm_omni.diffusion.postprocess.device_reduction import prepare_diffusion_media_for_transport
from vllm_omni.diffusion.postprocess.media import finalize_diffusion_media
from vllm_omni.diffusion.registry import get_diffusion_post_process_func
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.utils.chunked_video import ChunkedVideoMP4Session, PinnedChunkRing
from vllm_omni.diffusion.utils.guardrail_utils import is_guardrails_enabled
from vllm_omni.diffusion.utils.media_utils import count_mp4_frames
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.entrypoints.openai.video_api_utils import _encode_video_bytes, _PlanarFrameConverter
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
CODEC = {"preset": "ultrafast", "threads": "1", "crf": "23"}


@pytest.fixture(autouse=True)
def guardrail_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("vllm_omni.diffusion.models.cosmos3.guardrails")
    monkeypatch.setattr(module, "is_guardrails_enabled", is_guardrails_enabled, raising=False)
    monkeypatch.setattr(module, "check_video_safety", None, raising=False)
    monkeypatch.setitem(sys.modules, module.__name__, module)


def sim_pipeline(*, prefix: bool = True, noise: bool = False) -> Any:
    fake, _ = fake_pipeline(prefix=prefix)
    pipe: Any = object.__new__(Cosmos3NanoSimBimanualPipeline)
    vars(pipe).update(vars(fake))
    if noise:
        generator = torch.Generator().manual_seed(7)
        shaped = pipe._decode_live_latents

        def decode(state: Any, latent: torch.Tensor) -> torch.Tensor:
            video = torch.randn(shaped(state, latent).shape, generator=generator).mul(0.75)
            return video.to(latent.device, torch.bfloat16)

        pipe._decode_live_latents = decode
    return pipe


def sim_request(
    frames: int = 61,
    *,
    fps: Any = None,
    frame_rate: float | None = None,
    output_type: str | None = None,
    interpolate: bool = False,
    **extra: Any,
) -> DiffusionRequestBatch:
    base = request(frames, output_type=output_type, **extra)
    params = OmniDiffusionSamplingParams(
        extra_args=base.sampling_params.extra_args,
        output_type=output_type,
        num_frames=frames,
        num_inference_steps=4,
        fps=fps,
        frame_rate=frame_rate,
        enable_frame_interpolation=interpolate,
    )
    return DiffusionRequestBatch(
        requests=[OmniDiffusionRequest(prompt=base.prompts[0], sampling_params=params, request_id="mp4")]
    )


def api_server_mp4(pipe: Any, req: DiffusionRequestBatch, fps: float) -> bytes:
    media = prepare_diffusion_media_for_transport(
        pipe.forward(req).media, od_config=OmniDiffusionConfig(model=None), sampling_params=req.sampling_params
    )
    frames: Any = finalize_diffusion_media(media, sampling_params=req.sampling_params)["payload"]
    converter = _PlanarFrameConverter(max_workers=8)
    try:
        return _encode_video_bytes(frames["video"][0], fps=fps, video_codec_options=CODEC, frame_converter=converter)
    finally:
        converter.shutdown()


def encoder_threads() -> set[threading.Thread]:
    return {thread for thread in threading.enumerate() if thread.name == "chunked-mp4"}


@pytest.mark.parametrize("close_session", [True, False])
def test_flag_returns_one_mp4_from_the_worker(close_session: bool) -> None:
    pipe = sim_pipeline()
    result = pipe.forward(sim_request(preencode_mp4=True, close_session=close_session))
    (video,) = result.output["payload"]["video"]
    assert isinstance(video, bytes) and count_mp4_frames(video) == 61
    assert result.output["metadata"] == {"video": {"fps": 24.0, "frame_counts": [61]}}
    assert result.media is None and pipe._mp4_session is None
    assert close_session or pipe._states["test"].terminal
    assert ("test" in pipe._states) is not close_session
    pipe._decode_latents.assert_not_called()


def test_engine_post_process_step_returns_the_mp4_bytes() -> None:
    req = sim_request(fps=30.0, preencode_mp4=True)
    output = sim_pipeline().forward(req)
    (video,) = output.output["payload"]["video"]
    pack_diffusion_output_shm(output)
    unpack_diffusion_output_shm(output)
    engine = object.__new__(DiffusionEngine)
    engine.od_config = OmniDiffusionConfig(model=None, model_class_name="Cosmos3NanoSimBimanualPipeline")
    engine.post_process_func = get_diffusion_post_process_func(engine.od_config)
    engine._post_process_accepts_sampling_params = True
    (generated,) = engine.postprocess_output(req.requests[0], output)
    assert generated.images == [video] and isinstance(video, bytes)
    assert generated.final_output_type == "video"
    assert generated.multimodal_output == {"metadata": {"video": {"fps": 30.0, "frame_counts": [61]}}, "fps": 30.0}


@pytest.mark.parametrize("fps", [None, 30.0])
def test_worker_mp4_equals_api_server_encode(fps: float | None) -> None:
    files = []
    for flag in (False, True):
        pipe = sim_pipeline(noise=True)
        req = sim_request(fps=fps, preencode_mp4=flag, video_codec_options=CODEC)
        if flag:
            result = pipe.forward(req)
            assert result.output["metadata"]["video"] == {"fps": fps or 24.0, "frame_counts": [61]}
            files.extend(result.output["payload"]["video"])
        else:
            files.append(api_server_mp4(pipe, req, fps or 24))
    assert files[0] == files[1] and count_mp4_frames(files[1]) == 61


def test_long_rollout_transfers_each_chunk_before_the_next_decode(mocker: MockerFixture) -> None:
    transfer = mocker.spy(PinnedChunkRing, "transfer")
    pipe = sim_pipeline()
    decoded = pipe._decode_live_latents
    transfers_at_decode: list[int] = []

    def decode(state: Any, latent: torch.Tensor) -> torch.Tensor:
        transfers_at_decode.append(transfer.call_count)
        return decoded(state, latent)

    pipe._decode_live_latents = decode
    result = pipe.forward(sim_request(901, preencode_mp4=True))
    assert transfers_at_decode == list(range(114))
    assert [call.args[1].shape[1] for call in transfer.call_args_list] == [1, *[8] * 112, 4]
    assert result.output["metadata"]["video"]["frame_counts"] == [901]


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"preencode_mp4": False},
        {"preencode_mp4": None},
        {"preencode_batch_frames": 8},
        {"preencode_mp4": True, "guardrails": True, "preencode_batch_frames": 8},
        {"preencode_mp4": True, "chunk_only": True, "num_latent_frames": 2, "preencode_batch_frames": 8},
    ],
)
def test_full_decode_route_is_kept(mocker: MockerFixture, extra: dict[str, Any]) -> None:
    created = mocker.spy(ChunkedVideoMP4Session, "__init__")
    pipe = sim_pipeline()
    result = pipe.forward(sim_request(**extra))
    video = result.output["video"] if extra.get("guardrails") else result.media.video.tensor
    assert video.dtype == torch.float32 and video.shape[2] == (9 if extra.get("chunk_only") else 61)
    created.assert_not_called()


def test_request_on_an_existing_session_keeps_the_full_decode_route(mocker: MockerFixture) -> None:
    created = mocker.spy(ChunkedVideoMP4Session, "__init__")
    pipe = sim_pipeline(prefix=False)
    pipe.forward(sim_request(chunk_only=True, num_latent_frames=2, close_session=False))
    result = pipe.forward(sim_request(reset=False, preencode_mp4=True))
    assert result.media.video.tensor.dtype == torch.float32
    pipe._decode_latents.assert_called_once()
    created.assert_not_called()


def test_sim_transfer_keeps_the_full_decode_route(mocker: MockerFixture) -> None:
    created = mocker.spy(ChunkedVideoMP4Session, "__init__")
    pipe: Any = transfer_pipeline()
    doubles = vars(fake_pipeline(prefix=False)[0])
    vars(pipe).update({name: value for name, value in doubles.items() if name not in ("manifest", "resolution_policy")})
    pipe.manifest.digest = pipe.manifest.sampler_id = "cpu-fixture"
    pipe._prepare_conditioning = lambda contract, *, target_frame, **_: _TransferConditioning(
        contract, torch.zeros(1, 3, target_frame, 30, 52)
    )
    params = OmniDiffusionSamplingParams(
        extra_args={"depth": {"control": {"height": 480, "width": 832}}, "guardrails": False, "preencode_mp4": True},
        num_frames=5,
        num_inference_steps=4,
    )
    result = pipe.forward(
        DiffusionRequestBatch(requests=[OmniDiffusionRequest(prompt="test", sampling_params=params, request_id="mp4")])
    )
    assert result.media.video.tensor.shape[2] == 5
    created.assert_not_called()


def test_other_ranks_keep_the_full_decode_route(mocker: MockerFixture) -> None:
    created = mocker.spy(ChunkedVideoMP4Session, "__init__")
    mocker.patch.object(torch.distributed, "is_initialized", return_value=True)
    mocker.patch.object(torch.distributed, "get_rank", return_value=1)
    result = sim_pipeline().forward(sim_request(preencode_mp4=True))
    assert result.media.video.tensor.shape[2] == 61
    created.assert_not_called()


@pytest.mark.parametrize(
    "extra,match",
    [
        ({"preencode_mp4": "false"}, "preencode_mp4 must be a boolean"),
        ({"preencode_mp4": 1, "guardrails": True}, "preencode_mp4 must be a boolean"),
        ({"preencode_mp4": "false", "chunk_only": True, "num_latent_frames": 2}, "preencode_mp4 must be a boolean"),
        ({"output_type": "pt"}, "requires output_type='np'"),
        ({"interpolate": True}, "enable_frame_interpolation"),
        ({"preencode_batch_frames": 1}, "cannot be combined with preencode_batch_frames"),
        ({"preencode_batch_frames": 1000}, "cannot be combined with preencode_batch_frames"),
        ({"video_codec_options": "fast"}, "video_codec_options must be a JSON object"),
        ({"fps": 0, "frame_rate": 30.0}, "fps must be positive"),
        ({"fps": True, "frame_rate": 30.0}, "fps must be positive, got True"),
        ({"fps": [30.0]}, "fps must be numeric"),
    ],
)
def test_bad_request_is_rejected_before_any_session_change(
    mocker: MockerFixture, extra: dict[str, Any], match: str
) -> None:
    created = mocker.spy(ChunkedVideoMP4Session, "__init__")
    pipe = sim_pipeline()
    with pytest.raises(ARDiffusionRequestRejectedError, match=match):
        pipe.forward(sim_request(**{"preencode_mp4": True, **extra}))
    assert pipe._states == {}
    pipe._drop_session.assert_not_called()
    pipe._denoise_chunk.assert_not_called()
    created.assert_not_called()


@pytest.mark.parametrize("close_session", [True, False])
def test_encoder_failure_is_raised_after_the_last_chunk(mocker: MockerFixture, close_session: bool) -> None:
    before = encoder_threads()
    abort = mocker.spy(ChunkedVideoMP4Session, "abort")
    pipe = sim_pipeline()
    pipe._get_or_create_state = lambda name: pipe._states.setdefault(name, Cosmos3NanoSimBimanualSessionState(name))
    decoded = pipe._decode_live_latents
    sizes = iter([32, 16])
    pipe._decode_live_latents = lambda state, latent: decoded(state, latent)[..., : next(sizes, 32), :]
    with pytest.raises(ValueError, match="output dimensions or batch size changed"):
        pipe.forward(sim_request(preencode_mp4=True, close_session=close_session))
    assert pipe._denoise_chunk.call_count == 8 and decoded.call_count == 9
    abort.assert_called_once()
    assert pipe._mp4_session is None and encoder_threads() <= before
    mocker.patch.object(torch.distributed, "is_initialized", return_value=True)
    mocker.patch.object(torch.distributed, "get_rank", return_value=1)
    other_rank = sim_pipeline()
    other_rank.forward(sim_request(preencode_mp4=True, close_session=close_session))
    sessions = {name: state.terminal for name, state in pipe._states.items()}
    assert sessions == {name: state.terminal for name, state in other_rank._states.items()}
    assert sessions == ({} if close_session else {"test": True})
    mocker.stopall()
    (video,) = pipe.forward(sim_request(preencode_mp4=True)).output["payload"]["video"]
    assert count_mp4_frames(video) == 61 and encoder_threads() <= before


def test_finish_failure_keeps_the_session_terminal(mocker: MockerFixture) -> None:
    mocker.patch.object(ChunkedVideoMP4Session, "finish", side_effect=RuntimeError("mux failed"))
    pipe = sim_pipeline()
    with pytest.raises(RuntimeError, match="mux failed"):
        pipe.forward(sim_request(preencode_mp4=True, close_session=False))
    assert pipe._states["test"].terminal and pipe._mp4_session is None


def test_short_decode_is_refused_and_aborts_the_encoder(mocker: MockerFixture) -> None:
    before = encoder_threads()
    abort = mocker.spy(ChunkedVideoMP4Session, "abort")
    pipe = sim_pipeline()
    decoded = pipe._decode_live_latents
    cuts = iter([0, 1])
    pipe._decode_live_latents = lambda state, latent: decoded(state, latent)[:, :, next(cuts, 0) :]
    with pytest.raises(RuntimeError, match="Causal decoder returned 60 frames; expected 61"):
        pipe.forward(sim_request(preencode_mp4=True, close_session=False))
    abort.assert_called_once()
    assert pipe._states == {} and pipe._mp4_session is None
    assert encoder_threads() <= before


def test_failed_queue_drain_still_aborts_the_encoder(mocker: MockerFixture) -> None:
    abort = mocker.spy(ChunkedVideoMP4Session, "abort")
    pipe = sim_pipeline()
    pipe._decode_queue = mocker.Mock()
    pipe._decode_queue.close.side_effect = RuntimeError("drain failed")
    with pytest.raises(RuntimeError, match="drain failed"):
        pipe.forward(sim_request(preencode_mp4=True))
    abort.assert_called_once()
    assert pipe._mp4_session is None
