# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_omni.diffusion import output_formatter
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.output_formatter import (
    format_diffusion_outputs,
    format_empty_diffusion_outputs,
    normalize_diffusion_postprocess_output,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.entrypoints.openpi.action_contract import ActionOutput
from vllm_omni.entrypoints.openpi.serving import ServingRealtimeRobotOpenPI
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, pytest.mark.cpu]


def test_coalesced_events_keep_their_reporting_chunk():
    output = DiffusionOutput(chunk_index=4, coalesced_event_ids=["superseded"])
    metadata = output_formatter._stream_metadata_from_diffusion_output(output)
    assert metadata["coalesced_event_ids"] == ["superseded"]
    assert metadata["generation_chunk_index"] == 4


def _request(
    prompt: str | dict | None = None,
    *,
    num_outputs_per_prompt: int = 1,
) -> OmniDiffusionRequest:
    return OmniDiffusionRequest(
        prompt=prompt or "prompt",
        request_id="req-1",
        sampling_params=OmniDiffusionSamplingParams(
            num_inference_steps=1,
            num_outputs_per_prompt=num_outputs_per_prompt,
            resolution=512,
        ),
    )


def _config(model_class_name: str = "mock_model") -> SimpleNamespace:
    return SimpleNamespace(model_class_name=model_class_name)


@pytest.mark.parametrize("named", [False, True])
def test_robot_policy_envelope_formats_into_validated_openpi_actions(monkeypatch, named):
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: False)
    dense_actions = np.zeros((4, 3), dtype=np.float32)
    actions: ActionOutput = dense_actions
    config = {"action_horizon": 4, "action_space": "joint_position"}
    metadata = {"horizon": 4, "valid_steps": 2, "raw_action_dim": 32, "action_mode": "policy", "domain_id": 7}
    if named:
        actions = {"arm": dense_actions[None], "gripper": np.zeros((1, 4, 1), dtype=np.float32)}
        config["action_keys"] = ["arm", "gripper"]
    else:
        config["action_dim"] = 3
        metadata["action_dim"] = 3
    envelope = {"payload": {"actions": actions}, "metadata": {"actions": metadata}}
    postprocess_output = normalize_diffusion_postprocess_output(envelope)
    [result] = format_diffusion_outputs(
        request=_request(),
        od_config=_config(),
        diffusion_output=DiffusionOutput(output={"actions": actions}),
        output_data=envelope,
        postprocess_output=postprocess_output,
    )
    engine = SimpleNamespace(model_config={"policy_server_config": config})
    serving = ServingRealtimeRobotOpenPI(engine_client=engine)
    extracted = serving._extract_actions(result)
    assert result.multimodal_output["metadata"]["actions"] == metadata
    if named:
        assert isinstance(extracted, dict)
        assert isinstance(actions, dict)
        assert set(extracted) == set(actions)
        for key in actions:
            np.testing.assert_array_equal(extracted[key], actions[key])
    else:
        assert isinstance(extracted, np.ndarray)
        np.testing.assert_array_equal(extracted, actions)
    # Dynamic metadata must reach the validator, not just survive formatting.
    result.multimodal_output["metadata"]["actions"]["horizon"] = 3
    with pytest.raises(ValueError, match="horizon"):
        serving._extract_actions(result)


def test_formatter_preserves_single_video_audio_actions_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: False)
    postprocess_output = normalize_diffusion_postprocess_output(
        {
            "payload": {
                "video": ["frame-0"],
                "audio": "audio-0",
                "actions": "action-0",
            },
            "metadata": {
                "audio": {"sample_rate": 48000},
                "video": {"fps": 24.0},
                "actions": {"action_mode": "policy"},
            },
        }
    )

    results = format_diffusion_outputs(
        request=_request("prompt-0"),
        od_config=_config(),
        diffusion_output=DiffusionOutput(
            output=None,
            stage_durations={"execute": 1.25},
            peak_memory_mb=321.0,
        ),
        output_data={"raw": "output"},
        postprocess_output=postprocess_output,
    )

    assert len(results) == 1
    result = results[0]
    assert result.images == ["frame-0"]
    assert result.prompt == "prompt-0"
    assert result.final_output_type == "video"
    assert result.multimodal_output == {
        "metadata": {
            "audio": {"sample_rate": 48000},
            "video": {"fps": 24.0},
            "actions": {"action_mode": "policy"},
        },
        "audio": "audio-0",
        "audio_sample_rate": 48000,
        "fps": 24.0,
        "actions": "action-0",
    }
    assert result.stage_durations == {"execute": 1.25}
    assert result.peak_memory_mb == 321.0
    assert result.metrics == {
        "image_num": 1,
        "resolution": 512,
        "width": None,
        "height": None,
        "num_inference_steps": 1,
    }


def test_formatter_normalizes_payload_metadata_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: False)
    postprocess_output = normalize_diffusion_postprocess_output(
        {
            "payload": {
                "video": ["frame-0"],
                "actions": "action-0",
            },
            "metadata": {
                "actions": {
                    "raw_action_dim": 2,
                    "action_mode": "policy",
                    "domain_id": 7,
                },
                "common": {
                    "action_only_output": True,
                },
                "internal": {
                    "robolab_action_postprocess": object(),
                },
            },
        }
    )

    assert postprocess_output.outputs == {
        "video": ["frame-0"],
        "actions": "action-0",
    }
    assert postprocess_output.primary_key == "video"
    assert postprocess_output.metadata == {
        "actions": {
            "raw_action_dim": 2,
            "action_mode": "policy",
            "domain_id": 7,
        },
        "common": {
            "action_only_output": True,
        },
    }
    assert "internal" not in postprocess_output.metadata

    [result] = format_diffusion_outputs(
        request=_request("prompt-0"),
        od_config=_config(),
        diffusion_output=DiffusionOutput(output=None),
        output_data={"raw": "output"},
        postprocess_output=postprocess_output,
    )

    assert result.multimodal_output == {
        "metadata": postprocess_output.metadata,
        "actions": "action-0",
    }


def test_formatter_maps_trajectory_payload_to_request_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: False)
    latents = torch.zeros(2, 1, 4)
    timesteps = torch.tensor([1.0, 0.5])
    log_probs = torch.tensor([-0.1, -0.2])
    postprocess_output = normalize_diffusion_postprocess_output(
        {
            "payload": {
                "image": "image-0",
                "trajectory": {
                    "latents": latents,
                    "timesteps": timesteps,
                    "log_probs": log_probs,
                },
            },
            "metadata": {"trajectory": {"type": "denoising"}},
        }
    )

    [result] = format_diffusion_outputs(
        request=_request("prompt-0"),
        od_config=_config(),
        diffusion_output=DiffusionOutput(output=None),
        output_data={"raw": "output"},
        postprocess_output=postprocess_output,
    )

    assert result.images == ["image-0"]
    assert result.latents is latents
    assert result.trajectory_latents is latents
    assert result.trajectory_timesteps is timesteps
    assert result.trajectory_log_probs is log_probs
    assert result.multimodal_output == {
        "metadata": {"trajectory": {"type": "denoising"}},
        "trajectory": {
            "latents": latents,
            "timesteps": timesteps,
            "log_probs": log_probs,
        },
    }


def test_formatter_preserves_text_envelope_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: False)
    postprocess_output = normalize_diffusion_postprocess_output(
        {
            "payload": {"text": "caption"},
            "metadata": {"text": {"text_output": "caption"}},
        }
    )

    [result] = format_diffusion_outputs(
        request=_request("describe this"),
        od_config=_config(),
        diffusion_output=DiffusionOutput(output=None),
        output_data={"payload": {"text": "caption"}},
        postprocess_output=postprocess_output,
    )

    assert result.images == []
    assert result.prompt == "describe this"
    assert result.final_output_type == "text"
    assert result.multimodal_output == {
        "metadata": {"text": {"text_output": "caption"}},
        "text": "caption",
    }


@pytest.mark.parametrize(
    "text_metadata",
    [
        pytest.param({"think_text": "reasoning"}, id="sensenova-bagel-thinking"),
        pytest.param({"ar_generated_text": "reasoning"}, id="hunyuan-image3-cot"),
    ],
)
def test_formatter_preserves_image_with_reasoning_metadata(
    monkeypatch: pytest.MonkeyPatch,
    text_metadata: dict[str, str],
) -> None:
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: False)
    metadata = {"text": text_metadata}
    postprocess_output = normalize_diffusion_postprocess_output(
        {
            "payload": {"image": "image-0"},
            "metadata": metadata,
        }
    )

    [result] = format_diffusion_outputs(
        request=_request("generate an image"),
        od_config=_config(),
        diffusion_output=DiffusionOutput(output=None),
        output_data=None,
        postprocess_output=postprocess_output,
    )

    assert postprocess_output.primary_key == "image"
    assert result.images == ["image-0"]
    assert result.final_output_type == "image"
    assert result.multimodal_output == {"metadata": metadata}


def test_formatter_preserves_audio_output_with_model_sample_rate_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class AudioModel:
        audio_sample_rate = 44100

    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: True)
    monkeypatch.setattr(
        output_formatter.DiffusionModelRegistry,
        "_try_load_model_cls",
        lambda _: AudioModel,
    )
    postprocess_output = normalize_diffusion_postprocess_output(["waveform"])

    [result] = format_diffusion_outputs(
        request=_request("speak"),
        od_config=_config("audio_model"),
        diffusion_output=DiffusionOutput(output=["waveform"]),
        output_data=["waveform"],
        postprocess_output=postprocess_output,
    )

    assert result.images == []
    assert result.prompt == "speak"
    assert result.final_output_type == "audio"
    assert result.multimodal_output == {
        "audio": "waveform",
        "audio_sample_rate": 44100,
    }


def test_formatter_preserves_audio_model_video_audio_and_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: True)
    postprocess_output = normalize_diffusion_postprocess_output(
        {
            "video": ["frame-0"],
            "audio": "audio-0",
            "actions": "action-0",
            "audio_sample_rate": 16000,
            "fps": 30.0,
        }
    )

    [result] = format_diffusion_outputs(
        request=_request("watch and listen"),
        od_config=_config("audio_video_model"),
        diffusion_output=DiffusionOutput(output=None),
        output_data={"raw": "output"},
        postprocess_output=postprocess_output,
    )

    assert result.images == ["frame-0"]
    assert result.prompt == "watch and listen"
    assert result.final_output_type == "video"
    assert result.multimodal_output == {
        "metadata": {
            "audio": {"sample_rate": 16000},
            "video": {"fps": 30.0},
        },
        "audio": "audio-0",
        "audio_sample_rate": 16000,
        "fps": 30.0,
        "actions": "action-0",
    }


def test_formatter_uses_native_model_identity_for_diffusers_video_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: False)
    frames = [["frame-0", "frame-1"]]
    postprocess_output = normalize_diffusion_postprocess_output(frames)

    [result] = format_diffusion_outputs(
        request=_request("make a video"),
        od_config=_config("WanImageToVideoPipeline"),
        diffusion_output=DiffusionOutput(output=frames),
        output_data=frames,
        postprocess_output=postprocess_output,
    )

    assert result.images == frames
    assert result.final_output_type == "video"


def test_formatter_preserves_audio_only_postprocess_dict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: True)
    postprocess_output = normalize_diffusion_postprocess_output(
        {
            "audio": "waveform",
            "audio_sample_rate": 24000,
        }
    )

    [result] = format_diffusion_outputs(
        request=_request("speak"),
        od_config=_config("audio_model"),
        diffusion_output=DiffusionOutput(output=None),
        output_data={"raw": "output"},
        postprocess_output=postprocess_output,
    )

    assert result.images == []
    assert result.prompt == "speak"
    assert result.final_output_type == "audio"
    assert result.multimodal_output == {
        "metadata": {
            "audio": {"sample_rate": 24000},
        },
        "audio": "waveform",
        "audio_sample_rate": 24000,
    }


def test_formatter_preserves_single_prompt_multiple_audio_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: True)
    monkeypatch.setattr(
        output_formatter.DiffusionModelRegistry,
        "_try_load_model_cls",
        lambda _: None,
    )
    postprocess_output = normalize_diffusion_postprocess_output(["waveform-0", "waveform-1"])

    [result] = format_diffusion_outputs(
        request=_request("speak", num_outputs_per_prompt=2),
        od_config=_config("audio_model"),
        diffusion_output=DiffusionOutput(output=["waveform-0", "waveform-1"]),
        output_data=["waveform-0", "waveform-1"],
        postprocess_output=postprocess_output,
    )

    assert result.images == []
    assert result.prompt == "speak"
    assert result.final_output_type == "audio"
    assert result.multimodal_output == {"audio": ["waveform-0", "waveform-1"]}


def test_formatter_preserves_single_prompt_audio_and_action_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: False)
    postprocess_output = normalize_diffusion_postprocess_output(
        {
            "video": ["frame-0", "frame-1"],
            "audio": ["audio-0", "audio-1"],
            "actions": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            "fps": 12.5,
        }
    )

    results = format_diffusion_outputs(
        request=_request("prompt-0"),
        od_config=_config(),
        diffusion_output=DiffusionOutput(output=None),
        output_data={"raw": "output"},
        postprocess_output=postprocess_output,
    )

    assert len(results) == 1
    assert results[0].images == ["frame-0", "frame-1"]
    assert results[0].prompt == "prompt-0"
    assert results[0].multimodal_output["metadata"] == {"video": {"fps": 12.5}}
    assert results[0].multimodal_output["audio"] == ["audio-0", "audio-1"]
    assert results[0].multimodal_output["fps"] == 12.5
    torch.testing.assert_close(
        results[0].multimodal_output["actions"],
        torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
    )


def test_format_empty_diffusion_outputs_preserves_empty_response_shape() -> None:
    results = format_empty_diffusion_outputs(_request("prompt-0"))

    assert len(results) == 1
    assert [result.prompt for result in results] == ["prompt-0"]
    assert [result.images for result in results] == [[]]
    assert [result.metrics for result in results] == [{}]


def test_format_empty_diffusion_outputs_preserves_custom_output() -> None:
    [result] = format_empty_diffusion_outputs(
        _request("prompt-0"),
        finished=False,
        custom_output={"lifecycle": "started"},
    )

    assert result.custom_output == {"lifecycle": "started"}
    assert result.finished is False


@pytest.mark.parametrize("key", ["segmentation", "video_segmentation", "video_depth", "video_bodies"])
def test_formatter_routes_segmentation_payload_to_multimodal_output(
    monkeypatch: pytest.MonkeyPatch,
    key: str,
) -> None:
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: False)
    segmentation = {"masks": torch.zeros(1, 4, dtype=torch.uint8), "scores": torch.tensor([0.9])}
    postprocess_output = normalize_diffusion_postprocess_output({key: segmentation})

    [result] = format_diffusion_outputs(
        request=_request("prompt-0"),
        od_config=_config(),
        diffusion_output=DiffusionOutput(output=None),
        output_data={key: segmentation},
        postprocess_output=postprocess_output,
    )

    # Structured payloads are not images: they travel under their own key.
    assert result.images == []
    assert result.multimodal_output[key] is segmentation


def test_formatter_keeps_both_packed_latents_of_an_av_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Realization publishes `{video_latent, audio_latent}` as one packed AV
    # snapshot and the codec handoff reads both keys. The formatter used to keep
    # only the ones it recognised, so the audio half was silently dropped and a
    # downstream stage would receive half a snapshot.
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: False)
    payload = {
        "video_latent": torch.zeros(1, 1280, 96),
        "audio_latent": torch.zeros(1, 58, 32),
    }
    postprocess_output = normalize_diffusion_postprocess_output(
        {"payload": payload, "metadata": {"phase": "latent_ready"}}
    )

    [result] = format_diffusion_outputs(
        request=_request("prompt-0"),
        od_config=_config(),
        diffusion_output=DiffusionOutput(output=None, finished=False),
        output_data=payload,
        postprocess_output=postprocess_output,
    )

    assert set(payload) <= set(result.multimodal_output), (
        "both packed latents must survive formatting; dropping one hands the "
        f"codec half a snapshot (got {sorted(result.multimodal_output)})"
    )
    assert result.multimodal_output["audio_latent"] is payload["audio_latent"]
    assert result.multimodal_output["video_latent"] is payload["video_latent"]


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"packets": [{"payload": b"jpeg", "metadata": {"block": 0}}]}, id="duo_5_17"),
        pytest.param(
            {"rgb": torch.zeros(1, 3, 4, 4), "waveform": torch.zeros(1, 2, 16)},
            id="legacy_modes",
        ),
    ],
)
def test_formatter_keeps_the_codec_payload_the_projector_reads(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict,
) -> None:
    # The Codec stage returns `packets` for duo_5_17 and `rgb`/`waveform` for the
    # legacy modes, and DuoDataPlane.project reads those keys off the output
    # envelope. The formatter used to keep only a fixed key list, so a
    # successfully decoded block reached projection without its fields and
    # raised KeyError, which stopped AV delivery entirely.
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: False)
    postprocess_output = normalize_diffusion_postprocess_output(
        {"payload": payload, "metadata": {"session_id": "s", "fence": 0, "block": 0}}
    )

    [result] = format_diffusion_outputs(
        request=_request("prompt-0"),
        od_config=_config(),
        diffusion_output=DiffusionOutput(output=None, finished=True),
        output_data=payload,
        postprocess_output=postprocess_output,
    )

    missing = set(payload) - set(result.multimodal_output)
    assert not missing, (
        f"the codec payload keys must survive formatting; missing {sorted(missing)} "
        "would make the projector raise KeyError instead of publishing AV"
    )
    for key, value in payload.items():
        assert result.multimodal_output[key] is value


def test_plain_tensor_output_does_not_leak_the_primary_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Models that return a bare tensor (e.g. BooguImage) are normalized to
    # `{"output": <tensor>}` with `primary_key="output"`. That key must not be
    # copied into `multimodal_output`: it is the rendered response, already
    # served as `images`, and forwarding it duplicates the payload for every
    # such model rather than only for Duo.
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: False)
    image = torch.zeros(1, 3, 8, 8)
    postprocess_output = normalize_diffusion_postprocess_output(image)
    assert postprocess_output.primary_key == "output"

    [result] = format_diffusion_outputs(
        request=_request("a cat"),
        od_config=_config("BooguImagePipeline"),
        diffusion_output=DiffusionOutput(output=image),
        output_data=image,
        postprocess_output=postprocess_output,
    )

    assert result.images == [image]
    assert "output" not in result.multimodal_output, (
        "the generic `output` key is the rendered response, not a structured "
        f"handoff (got {sorted(result.multimodal_output)})"
    )
