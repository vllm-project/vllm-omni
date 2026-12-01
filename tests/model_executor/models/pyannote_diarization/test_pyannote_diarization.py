# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests of the pyannote diarizer stage model, its checkpoint converter and
the request-level merge of per-chunk speaker data."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_omni.model_executor.models.pyannote_diarization.configuration_pyannote_diarization import (
    PyannoteDiarizationConfig,
)
from vllm_omni.model_executor.models.pyannote_diarization.convert_checkpoint import (
    embedding_weights,
    segmentation_weights,
)
from vllm_omni.model_executor.models.pyannote_diarization.pyannote_diarization import PyannoteDiarizationModel
from vllm_omni.model_executor.models.pyannote_diarization.segmentation import FRAME_DURATION, FRAME_STEP, windows
from vllm_omni.utils.diarizer import speaker_turns

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

RATE = 16000
WINDOW = 10 * RATE
STEP = RATE


def _model() -> PyannoteDiarizationModel:
    torch.manual_seed(0)
    config = PyannoteDiarizationConfig()
    return PyannoteDiarizationModel(vllm_config=SimpleNamespace(model_config=SimpleNamespace(hf_config=config))).eval()


def test_whole_recording_windows_end_with_a_padded_window():
    chunks, starts = windows(torch.ones(int(12.5 * RATE)), WINDOW, STEP)

    assert starts == [0, STEP, 2 * STEP, 3 * STEP]
    assert chunks.shape == (4, WINDOW)
    # The last window starts where the full windows end and runs past the audio.
    assert chunks[3, : int(9.5 * RATE)].eq(1).all() and chunks[3, int(9.5 * RATE) :].eq(0).all()


def test_short_recording_has_one_padded_window():
    chunks, starts = windows(torch.ones(3 * RATE), WINDOW, STEP)

    assert starts == [0]
    assert chunks[0, : 3 * RATE].eq(1).all() and chunks[0, 3 * RATE :].eq(0).all()


def test_chunk_windows_start_inside_the_chunk_and_read_the_context():
    chunk, context = torch.ones(30 * RATE), torch.full((WINDOW,), 2.0)

    chunks, starts = windows(torch.cat([chunk, context]), WINDOW, STEP, starts_before=30 * RATE)

    assert starts == list(range(0, 30 * RATE, STEP))
    assert chunks[-1, :RATE].eq(1).all() and chunks[-1, RATE:].eq(2).all()


def test_forward_returns_speaker_data_per_request():
    model = _model()
    infos = [
        {"audio": torch.randn(15 * RATE + WINDOW), "context_samples": WINDOW},
        {"audio": torch.randn(4 * RATE), "context_samples": 0},
    ]

    output = model(input_ids=torch.zeros(2, dtype=torch.long), model_intermediate_buffer=infos)

    segmentation, embeddings, starts = (
        output.multimodal_outputs[f"diarization.{k}"] for k in ("segmentation", "embeddings", "starts")
    )
    assert [len(s) for s in starts] == [15, 1]
    assert torch.allclose(starts[0], torch.arange(15, dtype=torch.float32))
    assert segmentation[0].shape == (15, 589, 3) and segmentation[0].dtype == torch.uint8
    assert set(segmentation[0].unique().tolist()) <= {0, 1}
    assert embeddings[0].shape == (15, 3, 256) and embeddings[0].dtype == torch.float32
    assert segmentation[1].shape == (1, 589, 3) and embeddings[1].shape == (1, 3, 256)


def test_speaker_data_reaches_the_client_output():
    """The generation runner forwards only allowlisted output roots to the client."""
    from vllm_omni.utils.mm_outputs import partition_payload_list, split_mapping_outputs

    output = _model()(
        input_ids=torch.zeros(1, dtype=torch.long),
        model_intermediate_buffer=[{"audio": torch.randn(2 * RATE), "context_samples": 0}],
    )
    payloads = split_mapping_outputs(output.multimodal_outputs, 1, lambda tensor: tensor)

    inter_stage, client = partition_payload_list(payloads)

    assert inter_stage is None
    assert sorted(client[0]) == ["diarization.embeddings", "diarization.segmentation", "diarization.starts"]


def test_forward_without_payload_is_a_dummy_run():
    output = _model()(input_ids=torch.zeros(1, dtype=torch.long), model_intermediate_buffer=[{}])

    assert output.multimodal_outputs == {}


def test_forward_rejects_context_longer_than_the_audio():
    with pytest.raises(ValueError, match="context_samples"):
        _model()(
            input_ids=torch.zeros(1, dtype=torch.long),
            model_intermediate_buffer=[{"audio": torch.zeros(RATE), "context_samples": RATE}],
        )


def _pyannote_names(model: PyannoteDiarizationModel) -> tuple[dict, dict]:
    """Fake segmentation-3.0 and wespeaker checkpoints with pyannote's parameter names."""
    segmentation, embedding = {}, {"loss_func.W": torch.zeros(1)}
    for name, tensor in model.state_dict().items():
        if name.startswith("segmentation."):
            name = name.removeprefix("segmentation.")
            if name.startswith("sincnet.conv1d."):
                index = int(name.split(".")[2])
                name = name.replace(f"sincnet.conv1d.{index}.", f"sincnet.conv1d.{index + 1}.")
            name = name.replace("sincnet.sinc.", "sincnet.conv1d.0.filterbank.")
            segmentation[name] = torch.randn_like(tensor, dtype=torch.float32) if tensor.is_floating_point() else tensor
        else:
            embedding[f"resnet.{name.removeprefix('embedding.')}"] = tensor.clone()
    return segmentation, embedding


def test_converted_checkpoint_loads_every_weight():
    model = _model()
    segmentation, embedding = _pyannote_names(model)
    weights = {**segmentation_weights(segmentation), **embedding_weights(embedding)}

    loaded = _model().load_weights(weights.items())

    assert loaded == set(model.state_dict())
    lstm = "segmentation.lstm.weight_ih_l0"
    assert torch.equal(weights[lstm], segmentation["lstm.weight_ih_l0"])


def test_load_weights_rejects_incomplete_or_foreign_checkpoints():
    state = _model().state_dict()
    with pytest.raises(ValueError, match="lacks"):
        _model().load_weights(list(state.items())[1:])
    with pytest.raises(ValueError, match="unexpected"):
        _model().load_weights([*state.items(), ("decoder.weight", torch.zeros(1))])


# --- Request-level merge of per-chunk speaker data -------------------------------------------

VOICES = np.eye(4)[:2]  # two orthogonal speaker embeddings


def _speaker_at(t: float, timeline) -> int | None:
    return next((s for start, end, s in timeline if start <= t < end), None)


def _chunk_speaker_data(offset: float, length: float, total: float, timeline, is_last: bool, rng) -> dict:
    """What the diarizer stage returns for one chunk of a synthetic recording."""
    samples = int(length * RATE)
    if is_last:
        _, starts = windows(torch.zeros(samples), WINDOW, STEP)
    else:
        starts = list(range(0, samples, STEP))
    frame_times = np.arange(589) * FRAME_STEP + FRAME_DURATION / 2
    segmentation = np.zeros((len(starts), 589, 3), np.uint8)
    embeddings = rng.normal(size=(len(starts), 3, 4)).astype(np.float32)
    for w, start in enumerate(starts):
        slots: dict[int, int] = {}
        for f, t in enumerate(offset + start / RATE + frame_times):
            speaker = _speaker_at(t, timeline) if t < total else None
            if speaker is not None:
                slot = slots.setdefault(speaker, len(slots))
                segmentation[w, f, slot] = 1
        for speaker, slot in slots.items():
            embeddings[w, slot] = VOICES[speaker] + rng.normal(scale=0.05, size=4)
    return {"segmentation": segmentation, "embeddings": embeddings, "starts": np.asarray(starts, np.float32) / RATE}


def test_speakers_stay_consistent_across_chunk_boundaries():
    """A turn that straddles a chunk boundary keeps one label; one voice is
    never split; two voices never merge."""
    total, chunk = 50.0, 20.0
    timeline = [(0.0, 22.0, 0), (22.0, 38.0, 1), (38.0, total, 0)]
    rng = np.random.default_rng(0)
    offsets = [0.0, 20.0, 40.0]
    chunks = [_chunk_speaker_data(o, min(chunk, total - o), total, timeline, o + chunk >= total, rng) for o in offsets]
    config = PyannoteDiarizationConfig()

    turns = speaker_turns(chunks, offsets, config)

    assert len({speaker for _, _, speaker in turns}) == 2
    labels: dict[int | None, int] = {}
    for start, end, speaker in turns:
        truth = _speaker_at((start + end) / 2, timeline)
        assert labels.setdefault(truth, speaker) == speaker
    edges = sorted({round(t, 1) for start, end, _ in turns for t in (start, end)})
    assert edges[0] == pytest.approx(0.0, abs=0.1) and edges[-1] == pytest.approx(total, abs=0.1)
    # Speaker changes only at 22 s and 38 s: nothing breaks at the chunk boundaries (20 s, 40 s).
    assert edges[1:-1] == pytest.approx([22.0, 38.0], abs=0.1)
