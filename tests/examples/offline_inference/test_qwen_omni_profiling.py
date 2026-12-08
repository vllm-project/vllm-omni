# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from importlib import import_module
from unittest.mock import Mock

import pytest
import soundfile as sf
import torch
from vllm.outputs import CompletionOutput

from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.mm_outputs import MultimodalCompletionOutput, MultimodalPayload

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("model", "profile_args", "stages"),
    [
        ("qwen2_5_omni", ["--profiler-config", '{"profiler":"torch","torch_profiler_dir":"./perf"}'], [0]),
        ("qwen3_omni", ["--enable-profiler", "--profiler-stages", "0", "2"], [0, 2]),
    ],
    ids=["qwen2.5", "qwen3"],
)
@pytest.mark.parametrize("enabled", [False, True], ids=["unprofiled", "profiled"])
@pytest.mark.parametrize("py_generator", [False, True], ids=["list", "generator"])
def test_profile_covers_all_request_outputs(model, profile_args, stages, enabled, py_generator, tmp_path, monkeypatch):
    example = import_module(f"examples.offline_inference.{model}.end2end")
    argv = ["end2end.py", "--query-type", "text", "--output-wav", str(tmp_path)]
    if enabled:
        argv.extend(profile_args)
    if py_generator:
        argv.append("--py-generator")
    monkeypatch.setattr(sys, "argv", argv)

    exhausted = False

    def request_outputs():
        nonlocal exhausted
        text = CompletionOutput(index=0, text="world", token_ids=[1], cumulative_logprob=None, logprobs=None)
        yield OmniRequestOutput(request_id="req", final_output_type="text", prompt="hello", outputs=[text])
        audio = MultimodalCompletionOutput(
            index=0,
            text="",
            token_ids=[],
            cumulative_logprob=None,
            logprobs=None,
            multimodal_output=MultimodalPayload(tensors={"audio": torch.zeros(8)}),
        )
        yield OmniRequestOutput(request_id="req", final_output_type="audio", outputs=[audio])
        exhausted = True

    def generate(prompts, sampling_params_list=None, *, py_generator):
        assert len(prompts) == 1
        return request_outputs() if py_generator else list(request_outputs())

    def check_saved_outputs(*, stages=None):
        assert exhausted
        assert "world" in (tmp_path / "req.txt").read_text()
        assert sf.info(tmp_path / "output_req.wav").frames == 8

    engine = Mock(spec=example.Omni, num_stages=3)
    engine.generate.side_effect = generate
    engine.stop_profile.side_effect = check_saved_outputs
    monkeypatch.setattr(example, "Omni", Mock(return_value=engine))
    example.main(example.parse_args())

    methods = [name for name, _, _ in engine.method_calls]
    if enabled:
        assert methods == ["start_profile", "generate", "stop_profile", "close"]
        engine.start_profile.assert_called_once_with(stages=stages)
        engine.stop_profile.assert_called_once_with(stages=stages)
    else:
        assert methods == ["generate", "close"]
    assert engine.generate.call_args.kwargs["py_generator"] is py_generator
    check_saved_outputs()
