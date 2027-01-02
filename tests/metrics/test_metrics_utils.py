# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm.outputs import PoolingOutput, PoolingRequestOutput

from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.metrics import definitions as metric_defs
from vllm_omni.metrics.utils import (
    _format_table,
    coerce_positive_float_scalar,
    coerce_positive_int_scalar,
    count_audio_chunk_frames,
    count_audio_frames,
    count_image_pixels,
    count_tokens_from_outputs,
    count_video_frames,
    diffusion_output_metrics,
    extract_diffusion_scheduler_wait_ms,
    extract_diffusion_vae_decode_ms,
    extract_mm_output,
    iter_mm_outputs,
    iter_request_output_items,
    resolve_int_by_sequential_keys,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_pooling_output_has_no_multimodal_metrics() -> None:
    output = PoolingRequestOutput(
        request_id="judge",
        outputs=PoolingOutput(torch.tensor([0.1, 0.9])),
        prompt_token_ids=[1],
        num_cached_tokens=0,
        finished=True,
    )
    assert iter_mm_outputs(output) == []
    assert extract_mm_output(output) == {}


@pytest.mark.parametrize("container", [list, tuple])
def test_multimodal_metrics_preserve_completion_outputs(container) -> None:
    first = {"audio": [1.0]}
    second = {"audio": [2.0]}
    output = SimpleNamespace(
        outputs=container([SimpleNamespace(multimodal_output=first), SimpleNamespace(multimodal_output=second)])
    )
    assert iter_mm_outputs(output) == [first, second]
    assert extract_mm_output(output) == first


@pytest.mark.parametrize(
    ("shape", "expected_frames"),
    [
        ((1, 64, 64, 3), 1),
        ((3, 64, 64, 3), 3),
        ((4, 64, 64, 3), 4),
        ((8, 64, 64, 3), 8),
        ((3, 8, 64, 64), 8),
        ((1, 1, 64, 64, 3), 1),
        ((1, 3, 64, 64, 3), 3),
        ((1, 4, 64, 64, 3), 4),
        ((1, 3, 8, 64, 64), 8),
    ],
)
def test_count_video_frames_handles_short_channel_last_outputs(shape, expected_frames):
    assert count_video_frames(SimpleNamespace(shape=shape)) == expected_frames


@pytest.mark.parametrize(
    ("audio_chunk", "expected"),
    [
        (SimpleNamespace(shape=(2, 320)), 320),
        ([0.0, 0.0, 0.0], 3),
        (1.0, 1),
        (None, 0),
    ],
)
def test_count_audio_chunk_frames(audio_chunk: object, expected: int) -> None:
    assert count_audio_chunk_frames(audio_chunk) == expected


@pytest.mark.parametrize("shape", [(320,), (2, 1), (2, 320), (4, 2, 320)])
def test_audio_frame_hint_must_match_a_single_waveform(shape) -> None:
    mm_out = {"audio": SimpleNamespace(shape=shape), "metadata": {"audio": {"num_frames": 4}}}
    assert count_audio_frames(mm_out) == shape[-1]


def test_count_audio_frames_sums_audio_chunks() -> None:
    mm_out = {
        "audio": [
            SimpleNamespace(shape=(1, 120)),
            SimpleNamespace(shape=(2, 80)),
        ]
    }

    assert count_audio_frames(mm_out) == 200


def test_count_audio_frames_supports_model_outputs() -> None:
    mm_out = {
        "model_outputs": [
            SimpleNamespace(shape=(1, 120)),
            SimpleNamespace(shape=(2, 80)),
        ]
    }

    assert count_audio_frames(mm_out) == 200


@pytest.mark.parametrize("mm_out", [{}, {"audio": None}, {"model_outputs": None}])
def test_count_audio_frames_returns_zero_without_audio(mm_out: dict[str, object]) -> None:
    assert count_audio_frames(mm_out) == 0


def test_request_output_items_normalize_scalar_pooling_output() -> None:
    pooling_output = SimpleNamespace(data=SimpleNamespace(shape=(2, 2)))
    request_output = SimpleNamespace(outputs=pooling_output)

    assert iter_request_output_items(request_output) == (pooling_output,)
    assert iter_mm_outputs(request_output) == []


def test_iter_mm_outputs_preserves_scalar_multimodal_output() -> None:
    payload = {"audio": [1, 2, 3]}
    request_output = SimpleNamespace(
        outputs=SimpleNamespace(multimodal_output=payload),
    )

    assert iter_mm_outputs(request_output) == [payload]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, 0),
        (object(), 0),
        (SimpleNamespace(size=(10, 20)), 200),
        (SimpleNamespace(shape=(2, 3, 4, 5)), 40),
        (SimpleNamespace(shape=(3, 4, 5)), 20),
        (SimpleNamespace(shape=(6, 7, 3)), 42),
        (SimpleNamespace(shape=(6, 7)), 42),
    ],
)
def test_count_image_pixels(value: object, expected: int) -> None:
    assert count_image_pixels(value) == expected


def test_count_image_pixels_sums_nested_values() -> None:
    images = [
        SimpleNamespace(size=(10, 20)),
        (
            SimpleNamespace(shape=(3, 4, 5)),
            SimpleNamespace(shape=(6, 7, 3)),
        ),
    ]

    assert count_image_pixels(images) == 262


def test_count_tokens_from_outputs() -> None:
    engine_outputs = [
        SimpleNamespace(
            outputs=[
                SimpleNamespace(cumulative_token_ids=[1, 2, 3], token_ids=[3]),
                SimpleNamespace(cumulative_token_ids=None, token_ids=[4, 5]),
                SimpleNamespace(cumulative_token_ids=None, token_ids=None),
            ]
        ),
        SimpleNamespace(outputs=None),
        SimpleNamespace(
            outputs=[
                SimpleNamespace(cumulative_token_ids=[6], token_ids=[6]),
            ]
        ),
    ]

    assert count_tokens_from_outputs(engine_outputs) == 6


@pytest.mark.parametrize(
    ("durations", "expected_ms"),
    [
        # Default target.
        ({"QwenImagePipeline.vae.decode": 0.25, "QwenImagePipeline.diffuse": 2.0}, 250.0),
        # MammothModa2: prefixed VAE module.
        (
            {"MammothModa2DiTPipeline.gen_vae.decode": 0.5, "MammothModa2DiTPipeline.gen_transformer.forward": 3.0},
            500.0,
        ),
        # MiniMax-H3: latent decoders for video and audio are summed.
        (
            {
                "MiniMaxH3Pipeline.video_vae.decode_latent": 1.5,
                "MiniMaxH3Pipeline.audio_vae.decode_latent": 0.25,
                "MiniMaxH3Pipeline.decode": 2.0,
                "MiniMaxH3Pipeline.post_decode": 0.1,
            },
            1750.0,
        ),
        (
            {
                "MiniMaxH3Pipeline._decode_video_to_mp4": 4.5,
                "MiniMaxH3Pipeline.video_vae.decode_chunks": 3.0,
                "MiniMaxH3Pipeline.audio_vae.decode_latent": 0.5,
                "MiniMaxH3Pipeline.diffuse": 250.0,
            },
            3500.0,
        ),
    ],
)
def test_extract_vae_decode_ms_matches_vae_decode_targets(durations: dict[str, float], expected_ms: float) -> None:
    output = DiffusionOutput(stage_durations=durations)

    assert extract_diffusion_vae_decode_ms(output) == pytest.approx(expected_ms)


@pytest.mark.parametrize(
    "durations",
    [
        {"MiniMaxH3Pipeline.decode": 2.0, "MiniMaxH3Pipeline.post_decode": 0.1},
        {"Magi2Pipeline._decode_video": 1.0, "Magi2Pipeline._decode_audio": 0.5},
        {"QwenImagePipeline.vae.encode": 0.3, "QwenImagePipeline.diffuse": 2.0},
        {"SomePipeline.vae": 0.3, "SomePipeline.myvae.decode": 0.4},
        {},
    ],
)
def test_extract_vae_decode_ms_ignores_other_targets(durations: dict[str, float]) -> None:
    assert extract_diffusion_vae_decode_ms(DiffusionOutput(stage_durations=durations)) is None


def test_extract_vae_decode_ms_without_stage_durations() -> None:
    # Pipelines pass stage_durations=None when the profiler is off.
    assert extract_diffusion_vae_decode_ms(DiffusionOutput(stage_durations=None)) is None


def test_diffusion_output_metrics_reads_dict_or_first_list_entry() -> None:
    assert diffusion_output_metrics(SimpleNamespace(metrics={"k": 1})) == {"k": 1}
    assert diffusion_output_metrics(SimpleNamespace(metrics=[{"k": 2}, {"k": 3}])) == {"k": 2}
    assert diffusion_output_metrics(SimpleNamespace(metrics=[])) == {}
    assert diffusion_output_metrics(SimpleNamespace()) == {}


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (SimpleNamespace(metrics={metric_defs.SCHEDULER_QUEUE_WAIT_MS: 125.0}), 125.0),
        (SimpleNamespace(metrics={metric_defs.SCHEDULER_QUEUE_WAIT_MS: 0}), 0.0),
        (SimpleNamespace(metrics={}), None),
        (SimpleNamespace(), None),
    ],
)
def test_extract_diffusion_scheduler_wait_ms(output: object, expected: float | None) -> None:
    wait_ms = extract_diffusion_scheduler_wait_ms(output)
    if expected is None:
        assert wait_ms is None
    else:
        assert wait_ms == pytest.approx(expected)


@pytest.mark.parametrize(
    ("keys", "expected_headers"),
    [
        (["s0", "s0", "s0"], ["s0", "s0_2", "s0_3"]),
        (["s0", "s0", "s0_2"], ["s0", "s0_3", "s0_2"]),
        (["s0_2", "s0", "s0"], ["s0_2", "s0", "s0_3"]),
        (["s0", "s0", "s0_2", "s0_2"], ["s0", "s0_3", "s0_2", "s0_2_2"]),
        (["s0", "s0", "s0", "s0_2"], ["s0", "s0_3", "s0_4", "s0_2"]),
        (["s0", "s0", "s0_2_2", "s0_2", "s0_2"], ["s0", "s0_3", "s0_2_2", "s0_2", "s0_2_3"]),
    ],
)
def test_format_table_deduplicates_colliding_column_headers(keys: list[str], expected_headers: list[str]) -> None:
    rows = [{"stage": key, "latency_ms": idx} for idx, key in enumerate(keys)]
    rendered = _format_table("Collision", rows, value_fields=["latency_ms"], column_key="stage", column_prefix="")
    header_line = next(line for line in rendered.splitlines() if line.startswith("| Field"))
    headers = [cell.strip() for cell in header_line.strip("|").split("|")]
    assert headers == ["Field", *expected_headers]
    assert len(headers) == len(set(headers))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, 1),
        (24000, 24000),
        ("44100", 44100),
        (torch.tensor(16000), 16000),
        (torch.tensor(True), None),
        (True, None),
        (False, None),
        (0, None),
        (-5, None),
        (float("inf"), None),
        (float("-inf"), None),
        (float("nan"), None),
        ([True, False, float("inf"), 24000], 24000),
        ([True, False], None),
    ],
)
def test_coerce_positive_int_scalar_rejects_bool_and_non_finite(value: object, expected: int | None) -> None:
    assert coerce_positive_int_scalar(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (24.0, 24.0),
        (24, 24.0),
        ("29.97", 29.97),
        (torch.tensor(12.5), 12.5),
        (torch.tensor(True), None),
        (True, None),
        (False, None),
        (0, None),
        (-1.5, None),
        (float("inf"), None),
        (float("-inf"), None),
        (float("nan"), None),
        ("inf", None),
        ("nan", None),
        ([True, float("inf"), float("nan"), 30.0], 30.0),
        ([True, float("inf")], None),
    ],
)
def test_coerce_positive_float_scalar_rejects_bool_and_non_finite(value: object, expected: float | None) -> None:
    assert coerce_positive_float_scalar(value) == expected


def test_resolve_int_by_sequential_keys_skips_bool_and_non_finite() -> None:
    source = {"a": True, "b": float("inf"), "c": 24000}
    assert resolve_int_by_sequential_keys(source, ["a", "b", "c"]) == 24000
    assert resolve_int_by_sequential_keys({"a": True, "b": float("inf")}, ["a", "b"]) is None
