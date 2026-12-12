# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path

import pytest
import torch

from vllm_omni.engine.serialization import deserialize_additional_information, serialize_additional_information
from vllm_omni.model_executor.models.zonos3.ar_config import Zonos3Architecture
from vllm_omni.model_executor.models.zonos3.prompt import SILENCE_FRAME, Zonos3PromptBuilder, preset_voices, read_voice

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("with_speaker", [False, True])
def test_prompt_rows_and_roundtrip(tmp_path: Path, with_speaker: bool, release_params: dict):
    pytest.importorskip("zyphra_textnorm")
    architecture = Zonos3Architecture.from_params(release_params)
    builder = Zonos3PromptBuilder(architecture, str(tmp_path), "lm/zonos3_mini")
    speaker = torch.ones(192) if with_speaker else None
    prompt = builder.build("hello", normalize=False, speaker_embedding=speaker)
    info = deserialize_additional_information(serialize_additional_information(prompt["additional_information"]))
    frames = info["frame_ids"]
    offset = int(with_speaker)
    assert prompt["prompt_token_ids"] == [0] * (offset + 3 + 7 + 3)
    assert info["condition_start"] == offset
    assert info["condition_buckets"] == [10, 10, 30]
    assert info["has_audio_prefix"]
    assert frames[offset + 3 : -3, 10].tolist() == [2, *(192 + b for b in b"hello"), 3]
    assert frames[-1, :3].tolist() == list(SILENCE_FRAME[:3])
    assert frames[-1, 3:10].tolist() == [4097] * 7
    if with_speaker:
        assert info["speaker_row"] == 0
        torch.testing.assert_close(info["speaker_embedding"], speaker)
    else:
        assert "speaker_embedding" not in info
    assert builder.canonical_language("hi") == "hi"
    with pytest.raises(ValueError, match="Unsupported Zonos3 language"):
        builder.canonical_language("unknown")


def test_preset_voice_uses_embeddings_only(tmp_path: Path):
    import numpy as np

    directory = tmp_path / "gguf/voices/English"
    directory.mkdir(parents=True)
    np.save(directory / "Rupert_en-British_M_1.embedding.npy", np.ones((1, 192), dtype=np.float32))
    np.save(directory / "Other.codes.npy", np.zeros((1, 10), dtype=np.int32))
    voices = preset_voices(str(tmp_path))
    assert set(voices) == {"rupert", "rupert_en-british_m_1"}
    torch.testing.assert_close(read_voice(voices["rupert"]), torch.ones(192))
