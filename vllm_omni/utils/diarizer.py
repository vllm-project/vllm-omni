# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Diarizer stage for ``response_format=diarized_json`` transcriptions.

``--diarizer`` appends a stage after the ASR forced aligner (see
:func:`inject_diarizer_stage`). It returns per-window speaker data for each
audio chunk; serving clusters the windows of all chunks of one request into
speaker turns and assigns the aligned words to them.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from vllm.entrypoints.speech_to_text.transcription.protocol import TranscriptionWord

    from vllm_omni.config.stage_config import DeployConfig, PipelineConfig
    from vllm_omni.model_executor.models.pyannote_diarization.configuration_pyannote_diarization import (
        PyannoteDiarizationConfig,
    )

logger = logging.getLogger(__name__)

DIARIZER_ARCHITECTURE = "PyannoteDiarizationModel"
DIARIZER_INPUT_PROCESSOR = "vllm_omni.model_executor.stage_input_processors.diarizer.aligner2diarizer"


def inject_diarizer_stage(
    pipeline: PipelineConfig,
    deploy: DeployConfig,
    cli_overrides: dict[str, Any],
) -> tuple[PipelineConfig, DeployConfig]:
    """Append a diarizer stage after an injected ASR forced aligner when
    ``--diarizer`` names a converted pyannote checkpoint; no-op otherwise."""
    model = cli_overrides.get("diarizer")
    if not model:
        return pipeline, deploy

    from vllm_omni.config.stage_config import (
        StageDeployConfig,
        StageExecutionType,
        StagePipelineConfig,
    )
    from vllm_omni.config.transcription import ASR_ALIGNER_INPUT_PROCESSOR
    from vllm_omni.model_executor.stage_input_processors.diarizer import DIARIZATION_MODALITY

    source = pipeline.stages[-1]
    if source.custom_process_input_func != ASR_ALIGNER_INPUT_PROCESSOR:
        raise ValueError("--diarizer requires an ASR pipeline with --forced-aligner.")
    new_id = len(pipeline.stages)
    diarizer_ps = StagePipelineConfig(
        stage_id=new_id,
        model_stage="diarizer",
        # One forward over the request payload, no KV cache or sampling.
        execution_type=StageExecutionType.LLM_GENERATION,
        input_sources=(new_id - 1,),
        final_output=True,
        final_output_type=DIARIZATION_MODALITY,
        engine_output_type="latent",
        model_arch=DIARIZER_ARCHITECTURE,
        custom_process_input_func=DIARIZER_INPUT_PROCESSOR,
    )
    extended = replace(pipeline, stages=pipeline.stages + (diarizer_ps,))
    diarizer_ds = StageDeployConfig(
        stage_id=new_id,
        devices=cli_overrides.get("diarizer_device"),
        # Shares a device with the ASR and aligner stages; it allocates no KV cache.
        gpu_memory_utilization=0.05,
        engine_extras={
            "model": model,
            "hf_overrides": {"architectures": [DIARIZER_ARCHITECTURE]},
            "dtype": "float32",
            "skip_tokenizer_init": True,
        },
        async_scheduling=False,
        async_chunk=False,
    )
    deploy = replace(deploy, stages=list(deploy.stages) + [diarizer_ds])
    logger.info("[stage_init] Injected diarizer stage %d (model=%s)", new_id, model)
    return extended, deploy


def chunk_speaker_data(result: Any) -> dict[str, np.ndarray]:
    """One chunk's diarizer-stage output as numpy arrays (see ``PyannoteDiarizationModel``)."""
    from vllm_omni.model_executor.models.pyannote_diarization.pyannote_diarization import (
        OUTPUT_NAMES,
        OUTPUT_ROOT,
    )

    output = getattr(result, "multimodal_output", None) or {}
    nested = output.get(OUTPUT_ROOT) or {}
    data = {name: output.get(f"{OUTPUT_ROOT}.{name}", nested.get(name)) for name in OUTPUT_NAMES}
    missing = [name for name, value in data.items() if value is None]
    if missing:
        raise RuntimeError(f"The diarizer stage output lacks {missing}; it has {sorted(output)}.")
    return {name: _to_numpy(value) for name, value in data.items()}


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def speaker_turns(
    chunks: list[dict[str, np.ndarray]], offsets: list[float], config: PyannoteDiarizationConfig
) -> list[tuple[float, float, int]]:
    """Cluster the windows of every chunk of one recording into global speaker turns.

    Window starts are per chunk; ``offsets`` (seconds) put them on the recording's time axis.
    """
    from vllm_omni.model_executor.models.pyannote_diarization.clustering import diarize

    if not chunks:
        return []
    return diarize(
        np.concatenate([chunk["segmentation"] for chunk in chunks]),
        np.concatenate([chunk["starts"].astype(np.float64) + offset for chunk, offset in zip(chunks, offsets)]),
        np.concatenate([chunk["embeddings"] for chunk in chunks]),
        threshold=float(config.clustering_threshold),
        min_cluster_size=int(config.min_cluster_size),
        window_seconds=float(config.window_seconds),
    )


def _speaker_of(start: float, end: float, turns: list[tuple[float, float, int]]) -> int | None:
    """The speaker whose turns overlap [start, end] most, else the one with the nearest turn."""
    best, best_overlap, best_gap = None, 0.0, math.inf
    for turn_start, turn_end, speaker in turns:
        overlap = min(turn_end, end) - max(turn_start, start)
        gap = max(turn_start - end, start - turn_end, 0.0)
        if overlap > best_overlap or (best_overlap <= 0 and gap < best_gap):
            best, best_overlap, best_gap = speaker, max(overlap, 0.0), gap
    return best


def word_spans(text: str, words: list[str]) -> list[tuple[int, int]] | None:
    """Character span of each word in the transcript it was segmented from, else ``None``.

    Word segmentation keeps letters, digits and apostrophes and drops other
    characters, including inside a word ("U.S." -> "US"); those are skipped
    while matching.
    """

    def kept(ch: str) -> bool:
        return ch.isalnum() or ch == "'"

    spans: list[tuple[int, int]] = []
    pos = 0
    for word in words:
        start = pos
        while start < len(text) and not kept(text[start]):
            start += 1
        end = start
        for ch in word:
            while end < len(text) and not kept(text[end]):
                end += 1
            if end >= len(text) or text[end] != ch:
                return None
            end += 1
        spans.append((start, end))
        pos = end
    return spans


def speaker_segments(
    text: str, words: list[TranscriptionWord], turns: list[tuple[float, float, int]], separator: str
) -> list[dict[str, Any]]:
    """Runs of one speaker's words as ``diarized_json`` segments.

    Each word goes to the speaker of :func:`_speaker_of`; speakers are named in
    order of first appearance. A segment's text is the transcript slice from
    its first word to the next segment's first word, so punctuation and casing
    survive; it falls back to the joined aligner words when the words cannot be
    located in the transcript.
    """
    names: dict[int | None, str] = {}
    runs: list[dict[str, Any]] = []
    for index, word in enumerate(words):
        name = names.setdefault(_speaker_of(word.start, word.end, turns), f"SPEAKER_{len(names):02d}")
        if runs and runs[-1]["speaker"] == name:
            runs[-1]["end"] = word.end
            runs[-1]["last"] = index
        else:
            runs.append({"speaker": name, "start": word.start, "end": word.end, "first": index, "last": index})

    spans = word_spans(text, [word.word for word in words])
    if spans is None and words:
        logger.warning("Aligned words do not match the transcript; diarized segment text joins the words instead.")
    segments = []
    for i, run in enumerate(runs):
        if spans is None:
            segment_text = separator.join(word.word for word in words[run["first"] : run["last"] + 1])
        else:
            begin = 0 if i == 0 else spans[run["first"]][0]
            end = spans[runs[i + 1]["first"]][0] if i + 1 < len(runs) else len(text)
            segment_text = text[begin:end].strip()
        segments.append(
            {
                "id": f"seg_{i}",
                "start": run["start"],
                "end": run["end"],
                "text": segment_text,
                "speaker": run["speaker"],
            }
        )
    return segments
