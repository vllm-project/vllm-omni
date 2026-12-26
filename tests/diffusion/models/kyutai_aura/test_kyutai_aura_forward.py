# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Kyutai AURA ``forward`` without weights: the video ends with the speech, offline and when streaming.

The chunk generator and the speech loader are stand-ins; ``forward``, ``_request_inputs`` and the crop run
as written."""

import subprocess
import sys
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from vllm_omni.diffusion.models.kyutai_aura import pipeline_kyutai_aura as module
from vllm_omni.diffusion.models.kyutai_aura.audio import chunks_for_frames, video_frames_for
from vllm_omni.diffusion.models.kyutai_aura.config import KYUTAI_AURA_1_3B
from vllm_omni.diffusion.models.kyutai_aura.pipeline_kyutai_aura import KyutaiAuraPipeline

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]
SAMPLE_RATE = 24000


def _planned_sizes(speech_frames: int) -> list[int]:
    """Chunk sizes of the plan for ``speech_frames``, made with the pipeline's own planner."""
    cfg = KYUTAI_AURA_1_3B
    chunks = chunks_for_frames(speech_frames, cfg.video_frames_per_chunk, cfg.first_chunk_shortfall)
    return [cfg.video_frames_per_chunk - cfg.first_chunk_shortfall] + [cfg.video_frames_per_chunk] * (chunks - 1)


def _run(monkeypatch, sizes: list[int] | None, speech_samples: int, streaming: bool, planned: list | None = None):
    requested: list[int] = []
    emitted: list = []

    def generate_chunks(image, audio, prompt, seed=42, num_chunks=None, speech_frames=None):
        if planned is not None:
            planned.append(speech_frames)
        plan = sizes if sizes is not None else _planned_sizes(speech_frames)
        for index, size in enumerate(plan):
            requested.append(index)
            yield index, len(plan), torch.zeros(3, size, 4, 4)

    pipeline = KyutaiAuraPipeline.__new__(KyutaiAuraPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.cfg = KYUTAI_AURA_1_3B
    pipeline.od_config = SimpleNamespace(streaming_output=streaming)
    pipeline.audio_features = cast(Any, SimpleNamespace(sample_rate=SAMPLE_RATE))
    pipeline.generate_chunks = generate_chunks
    monkeypatch.setattr(module, "load_speech", lambda audio, rate: np.arange(speech_samples, dtype=np.float32))
    monkeypatch.setattr(module, "get_emit_chunk", lambda: emitted.append)
    request = SimpleNamespace(
        prompts=[{"prompt": "A person speaking.", "multi_modal_data": {"image": object(), "audio": "speech.wav"}}],
        sampling_params=SimpleNamespace(resolved_frame_rate=None, extra_args={}, seed=None),
        is_dummy_run=lambda: False,
    )
    return pipeline.forward(request), emitted, requested


def test_offline_video_ends_with_the_speech(monkeypatch):
    # The model-card sample: 9.08 s of speech, a plan of 10 chunks (157 frames).
    outputs, emitted, requested = _run(monkeypatch, [13] + [16] * 9, 217920, streaming=False)
    video, waveform, sample_rate, fps = outputs[0].output
    assert video.shape[2] == 146 and fps == KYUTAI_AURA_1_3B.fps
    assert len(waveform) == 217920 and sample_rate == SAMPLE_RATE
    assert emitted == [] and requested == list(range(10))


def test_streaming_stops_with_the_speech_and_reports_what_was_sent(monkeypatch):
    # The last video frame covers a partial audio frame period.
    speech_samples = 35991
    outputs, emitted, requested = _run(monkeypatch, [13, 16, 16], speech_samples, streaming=True)
    assert [(out.chunk_index, out.output[0].shape[2]) for out in emitted] == [(0, 13), (1, 11)]
    first, second = [out.output for out in emitted]
    assert first[2:] == second[2:] == (SAMPLE_RATE, 16)
    assert len(first[1]) == 13 * SAMPLE_RATE // 16
    np.testing.assert_array_equal(np.concatenate([first[1], second[1]]), np.arange(speech_samples, dtype=np.float32))
    assert requested == [0, 1]  # the third chunk is never generated
    finished = outputs[0]
    assert finished.finished and (finished.chunk_index, finished.total_chunks) == (1, 2)


# Speech lengths at the first chunk's edge (13 frames) and the next chunk's (29), and 0.9 s.
SHORT_CLIPS = [13 * 1500, 14 * 1500, 15 * 1500, 16 * 1500, 29 * 1500, 30 * 1500, 21600, 13 * 1500 + 1]


@pytest.mark.parametrize("speech_samples", SHORT_CLIPS)
def test_offline_video_covers_short_speech_and_keeps_every_sample(monkeypatch, speech_samples):
    planned: list = []
    outputs, _, _ = _run(monkeypatch, None, speech_samples, streaming=False, planned=planned)
    video, waveform, _, fps = outputs[0].output
    speech_frames = video_frames_for(speech_samples, SAMPLE_RATE, fps)
    assert planned == [speech_frames]  # forward plans the chunks for the frames it crops to
    assert video.shape[2] == speech_frames  # no frame short of the speech
    assert len(waveform) == speech_samples  # and no speech sample cut


def test_generate_chunks_plans_for_the_first_chunks_shortfall(monkeypatch):
    """The real generate_chunks with stand-in model parts: 0.8 s of 25 Hz features span 13 frames, one chunk;
    0.9 s of speech needs 15 frames, so the plan has two chunks (13 + 16 frames)."""
    pipeline = KyutaiAuraPipeline.__new__(KyutaiAuraPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.cfg = KYUTAI_AURA_1_3B
    cast(Any, pipeline).device = torch.device("cpu")
    pipeline.audio_features = cast(Any, lambda audio: torch.zeros(1, 20, 4))
    pipeline.load_portrait = cast(Any, lambda image: image)
    pipeline.encode_reference = cast(Any, lambda portrait: torch.zeros(1, 1, 1, 4, 4))
    pipeline.encode_prompt = cast(Any, lambda prompt: None)
    pipeline.chunk_generator = cast(Any, lambda seed, chunk: None)
    pipeline.transformer = cast(Any, SimpleNamespace(encode_audio=lambda features: features))
    pipeline.vae = cast(Any, SimpleNamespace(_cached_conv_counts={"decoder": 0}))
    pipeline._sample_chunk = cast(Any, lambda *args: None)
    pipeline.decode_chunk = cast(Any, lambda x0, cache, first: torch.zeros(3, 13 if first else 16, 1, 1))
    monkeypatch.setattr(
        module.RollingChunkKVCache, "for_config", classmethod(lambda cls, *a: SimpleNamespace(advance=lambda: None))
    )
    assert [total for _, total, _ in pipeline.generate_chunks(None, "speech.wav")] == [1]
    chunks = list(pipeline.generate_chunks(None, "speech.wav", speech_frames=15))
    assert [(total, video.shape[1]) for _, total, video in chunks] == [(2, 13), (2, 16)]


@pytest.mark.parametrize("speech_samples", SHORT_CLIPS)
def test_streaming_covers_short_speech(monkeypatch, speech_samples):
    _, emitted, _ = _run(monkeypatch, None, speech_samples, streaming=True)
    speech_frames = video_frames_for(speech_samples, SAMPLE_RATE, KYUTAI_AURA_1_3B.fps)
    assert sum(out.output[0].shape[2] for out in emitted) == speech_frames


def test_importing_config_does_not_load_the_pipeline():
    package = "vllm_omni.diffusion.models.kyutai_aura"
    heavy = (module.__name__, f"{package}.transformer", f"{package}.audio")
    code = (
        "import sys\n"
        f"import {package}.config\n"
        f"loaded = [name for name in {heavy!r} if name in sys.modules]\n"
        "assert not loaded, loaded\n"
        f"import {package} as package\n"
        "exports = {name: getattr(package, name) for name in package.__all__}\n"
        f"assert exports['KyutaiAuraPipeline'].__module__ == {module.__name__!r}\n"
        f"assert exports['get_kyutai_aura_post_process_func'].__module__ == {module.__name__!r}\n"
        f"assert exports['KyutaiAuraTransformer'].__module__ == {package + '.transformer'!r}\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_native_resolver_does_not_load_the_pipeline(tmp_path):
    package = "vllm_omni.diffusion.models.kyutai_aura"
    heavy = (module.__name__, f"{package}.transformer", f"{package}.audio")
    code = (
        "import sys\n"
        "from vllm_omni.diffusion.utils.hf_utils import resolve_native_diffusion_model_class\n"
        f"for model in ('/nonexistent/model', {str(tmp_path)!r}):\n"
        "    assert resolve_native_diffusion_model_class(model) is None, model\n"
        f"assert {package + '.config'!r} in sys.modules\n"
        f"loaded = [name for name in {heavy!r} if name in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
