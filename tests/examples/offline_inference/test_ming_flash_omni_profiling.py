# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from unittest.mock import ANY, Mock, call

import pytest
import soundfile as sf
import torch
from vllm.outputs import CompletionOutput

from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.mm_outputs import MultimodalCompletionOutput, MultimodalPayload

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("sample_rate", [None, 22050])
def test_ming_profile_finishes_after_a_wav_write_fails(monkeypatch, tmp_path, sample_rate, capsys):
    from examples.offline_inference.ming_flash_omni import end2end

    processor = Mock(spec=end2end.MingFlashOmniProcessor)
    processor.apply_chat_template.return_value = "prompt"
    monkeypatch.setattr(end2end.AutoProcessor, "from_pretrained", Mock(return_value=processor))
    engine = Mock(spec=end2end.Omni, num_stages=2)
    monkeypatch.setattr(end2end, "Omni", Mock(return_value=engine))
    monkeypatch.setattr(
        sys, "argv", ["end2end.py", "--enable-profiler", "--profiler-stages", "1", "--output-dir", str(tmp_path)]
    )

    text = CompletionOutput(index=0, text="answer", token_ids=[1], cumulative_logprob=None, logprobs=None)
    audio = MultimodalCompletionOutput(
        index=0,
        text="",
        token_ids=[],
        cumulative_logprob=None,
        logprobs=None,
        multimodal_output=MultimodalPayload(
            tensors={"audio": torch.zeros(8)}, metadata={"sr": sample_rate} if sample_rate is not None else {}
        ),
    )
    (tmp_path / "blocked.wav").mkdir()
    engine.generate.return_value = [
        OmniRequestOutput(request_id="req", final_output_type="text", prompt="prompt", outputs=[text]),
        OmniRequestOutput(request_id="blocked", final_output_type="audio", outputs=[audio]),
        OmniRequestOutput(request_id="req", final_output_type="audio", outputs=[audio]),
    ]

    def check_files(*, stages):
        assert (tmp_path / "req.txt").read_text() == "Prompt:\nprompt\nText Output:\nanswer\n"
        assert f"Failed writing audio file {tmp_path / 'blocked.wav'}" in capsys.readouterr().out
        info = sf.info(tmp_path / "req.wav")
        assert (info.frames, info.samplerate) == (8, sample_rate or 44100)

    engine.stop_profile.side_effect = check_files
    with pytest.raises(OSError, match="blocked.wav"):
        end2end.main(end2end.parse_args())
    assert engine.method_calls == [
        call.start_profile(stages=[1]),
        call.generate([{"prompt": "prompt"}], ANY),
        call.stop_profile(stages=[1]),
        call.close(),
    ]
