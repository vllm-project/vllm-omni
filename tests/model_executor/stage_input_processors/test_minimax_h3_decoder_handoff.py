# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from unittest.mock import Mock
from uuid import uuid4

import pytest
import torch
from vllm import SamplingParams

from tests.diffusion.test_diffusion_stage_payload import HANDLE_KEY, _make_runner, _make_sender
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_decoder import MiniMaxH3DecoderPipeline
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
from vllm_omni.engine.stage_init_utils import _resolve_omni_metadata_hook
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.minimax_h3.conditioning import MINIMAX_H3_ENCODER_REQUEST_KEY
from vllm_omni.model_executor.models.minimax_h3.pipeline import MINIMAX_H3_DECODE_PIPELINE
from vllm_omni.model_executor.stage_input_processors.minimax_h3 import (
    prepare_encoder_prompt,
    prepare_encoder_prompt_with_decoder,
)
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _wire_roundtrip(formatted):
    # Roundtrip the same result envelope used by StageDiffusionProc.
    wire = OmniSerializer.serialize({"type": "result", "output": formatted})
    restored = OmniSerializer.deserialize(wire)["output"]
    assert isinstance(restored, OmniRequestOutput)
    return restored


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("preencode_mp4", [False, True])
@pytest.mark.parametrize("reject_put", [False, True], ids=["shm", "inline_fallback"])
def test_decoder_handoff_preserves_latent_lists_and_decode_parameters(dtype, preencode_mp4, reject_put, monkeypatch):
    video_latents = [
        torch.arange(48, dtype=dtype).reshape(1, 2, 3, 2, 4),
        torch.arange(64, dtype=dtype).reshape(1, 2, 4, 2, 4).neg(),
    ]
    audio_latents = [
        torch.arange(30, dtype=dtype).reshape(1, 3, 10),
        torch.arange(36, dtype=dtype).reshape(1, 3, 12).neg(),
    ]
    decode_parameters = {
        "height": 256,
        "width": 448,
        "preencode_mp4": preencode_mp4,
        "video_codec_options": {"crf": "18", "preset": "fast"},
        "preencode_batch_frames": 7,
    }
    prompt = {
        "prompt": "A bird sings beside a river.",
        "additional_information": {"encoder_output": {"conditioning": torch.ones(3)}},
        "multi_modal_data": {"video": "original-reference.mp4"},
    }
    request = OmniDiffusionRequest(
        prompt=prompt,
        request_id=f"decode-{uuid4().hex}",
        sampling_params=OmniDiffusionSamplingParams(seed=42, num_outputs_per_prompt=2),
    )
    _, denoise_stage, decode_stage = MINIMAX_H3_DECODE_PIPELINE.stages
    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.stage_role = denoise_stage.stage_role
    pipeline.load_vae_decoder = False
    pipeline._prepare_request_inputs = lambda prompt, sampling: {
        **decode_parameters,
        "seed": sampling.seed,
        "num_outputs": sampling.num_outputs_per_prompt,
    }
    pipeline._denoise_kwargs = lambda context: {}
    pipeline.diffuse = Mock(side_effect=list(zip(video_latents, audio_latents, strict=True)))
    [result] = pipeline.run_stage(DiffusionRequestBatch([request]))
    assert [call.kwargs["seed"] for call in pipeline.diffuse.call_args_list] == [42, 43]
    result.stage_durations = {"MiniMaxH3Pipeline.diffuse": 1.0}
    result.peak_memory_mb = 10.0
    connector = SharedMemoryConnector({})
    try:
        if reject_put:
            monkeypatch.setattr(connector, "put", Mock(return_value=(False, 0, None)))
            monkeypatch.setattr(connector, "get_with_deadline", Mock(side_effect=AssertionError("unexpected get")))
        sender = _make_sender(connector, payload_keys=denoise_stage.stage_output_payload_keys, send_stages=("1", "2"))
        sender._maybe_send_stage_payload([request], [result])
        engine = object.__new__(DiffusionEngine)
        [formatted] = engine.postprocess_output(request, result)
        source = _wire_roundtrip(formatted)
        assert source.images == []
        assert source.latents is None
        assert source.stage_durations == result.stage_durations
        assert source.peak_memory_mb == result.peak_memory_mb
        assert set(source.custom_output) == ({"minimax_h3_decode"} if reject_put else {HANDLE_KEY})

        handoff_processor = _resolve_omni_metadata_hook(decode_stage.custom_process_input_func)
        assert handoff_processor is not None
        [decoder_prompt] = handoff_processor([source], prompt=prompt)
        assert decoder_prompt["prompt"] == prompt["prompt"]
        assert "additional_information" not in decoder_prompt
        assert "multi_modal_data" not in decoder_prompt
        request.prompt = OmniSerializer.deserialize(OmniSerializer.serialize(decoder_prompt))
        receiver = _make_runner(connector, payload_keys=decode_stage.stage_input_payload_keys, recv_stages=("1", "2"))
        receiver._maybe_recv_stage_payload(request)
        if reject_put:
            connector.put.assert_called_once()
            connector.get_with_deadline.assert_not_called()
    finally:
        connector.close()

    handoff = request.prompt["additional_information"]["minimax_h3_decode"]
    assert {key: handoff[key] for key in decode_parameters} == decode_parameters
    for name, expected in (("video_latents", video_latents), ("audio_latents", audio_latents)):
        assert isinstance(handoff[name], list)
        assert len(handoff[name]) == len(expected)
        for actual, reference in zip(handoff[name], expected, strict=True):
            assert actual.device.type == "cpu"
            assert actual.shape == reference.shape
            assert actual.dtype == reference.dtype
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    if preencode_mp4:
        decoder = object.__new__(MiniMaxH3DecoderPipeline)
        torch.nn.Module.__init__(decoder)
        decoder.stage_role = decode_stage.stage_role
        decoder.od_config = receiver.od_config
        decoder.device = torch.device("cpu")

        def encode(video, audio, *, frame_counts, **options):
            assert options == {
                "height": 256,
                "width": 448,
                "video_codec_options": {"crf": "18", "preset": "fast"},
                "batch_frames": 7,
                "trim": None,
            }
            assert audio.dtype == video.dtype == dtype
            frame_counts.append(int(video.shape[2]))
            return b"mp4"

        decoder.decode_to_mp4 = encode
        [decoded] = decoder.run_stage(DiffusionRequestBatch([request]))
        assert decoded.output.video == [b"mp4", b"mp4"]
        assert decoded.output.frame_counts == [3, 4]


def test_three_stage_encoder_prompt_uses_dit_sampling_parameters():
    prompt = {"prompt": "A bird sings beside a river."}
    encoder_params = SamplingParams(max_tokens=1, temperature=0.0)
    dit_params = OmniDiffusionSamplingParams(
        height=256,
        width=448,
        num_frames=107,
        fps=24,
        extra_args={"task": "t2va", "aspect_ratio": "16:9", "duration": 4.4},
    )
    # Decoder params differ deliberately; using them would reject text-only T2VA as Ref2VA.
    decoder_params = OmniDiffusionSamplingParams(
        height=512,
        width=512,
        extra_args={"task": "ref2va"},
    )
    expected = prepare_encoder_prompt(prompt, [encoder_params, dit_params])
    prepared = prepare_encoder_prompt_with_decoder(prompt, [encoder_params, dit_params, decoder_params])
    assert prepared == expected
    request_metadata = prepared["additional_information"]["meta"][MINIMAX_H3_ENCODER_REQUEST_KEY]
    assert request_metadata["task"] == "t2va"
    assert (request_metadata["height"], request_metadata["width"]) == (256, 448)
    assert prepared["multi_modal_data"] is None
    assert prompt == {"prompt": "A bird sings beside a river."}
