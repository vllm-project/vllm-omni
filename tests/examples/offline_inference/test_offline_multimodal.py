# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from importlib import import_module
from unittest.mock import Mock

import pytest
import soundfile as sf
import torch
from vllm import SamplingParams
from vllm.outputs import CompletionOutput

from vllm_omni.entrypoints import offline_multimodal
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.mm_outputs import MultimodalCompletionOutput, MultimodalPayload

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("model", "profile_args", "stages"),
    [
        ("qwen2_5_omni", ["--profiler-config", '{"profiler":"torch","torch_profiler_dir":"./perf"}'], [0]),
        ("qwen3_omni", ["--enable-profiler", "--profiler-stages", "0", "2"], [0, 2]),
        ("minicpmo", ["--enable-profiler", "--profiler-stages", "1"], [1]),
    ],
    ids=["qwen2.5", "qwen3", "minicpmo"],
)
@pytest.mark.parametrize("enabled", [False, True], ids=["unprofiled", "profiled"])
@pytest.mark.parametrize("py_generator", [False, True], ids=["list", "generator"])
def test_profile_covers_all_request_outputs(model, profile_args, stages, enabled, py_generator, tmp_path, monkeypatch):
    example = import_module(f"examples.offline_inference.{model}.end2end")
    argv = ["end2end.py", "--query-type", "text", "--output-wav", str(tmp_path / "old"), "--output-dir", str(tmp_path)]
    if enabled:
        argv.extend(profile_args)
    if py_generator:
        argv.append("--py-generator")
    monkeypatch.setattr(sys, "argv", argv)

    exhausted = False
    waveform = torch.arange(-4, 4, dtype=torch.float32) / 8

    def request_outputs():
        nonlocal exhausted
        text = CompletionOutput(index=0, text="world", token_ids=[1], cumulative_logprob=None, logprobs=None)
        yield OmniRequestOutput(request_id="req", final_output_type="text", prompt="hello", outputs=[text])
        audio_data: torch.Tensor | list[torch.Tensor] = waveform
        if model != "qwen2_5_omni":
            audio_data = list(waveform.bfloat16().reshape(1, -1).split(3, dim=1))
        audio = MultimodalCompletionOutput(
            index=0,
            text="",
            token_ids=[],
            cumulative_logprob=None,
            logprobs=None,
            multimodal_output=MultimodalPayload.from_dict({"audio": audio_data}),
        )
        yield OmniRequestOutput(request_id="req", final_output_type="audio", outputs=[audio])
        exhausted = True

    def generate(prompts, sampling_params_list=None, *, py_generator):
        assert len(prompts) == 1
        assert prompts[0]["prompt"].endswith("<|tts_bos|>") == (model == "minicpmo")
        return request_outputs() if py_generator else list(request_outputs())

    def check_saved_outputs(*, stages=None):
        assert exhausted
        assert (tmp_path / "req.txt").read_text() == "Prompt:\nhello\nvllm_text_output:\nworld\n"
        samples, rate = sf.read(tmp_path / "output_req.wav", dtype="float32")
        assert rate == 24000
        torch.testing.assert_close(torch.from_numpy(samples), waveform)

    engine = Mock(spec=offline_multimodal.Omni, num_stages=3, default_sampling_params_list=[SamplingParams()] * 3)
    engine.generate.side_effect = generate
    engine.stop_profile.side_effect = check_saved_outputs
    monkeypatch.setattr(offline_multimodal, "Omni", Mock(return_value=engine))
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


@pytest.mark.parametrize(
    ("example_name", "model_id", "engine_flags", "engine_overrides", "budgets", "thinker_temperature", "talker_stop"),
    [
        (
            "qwen2_5_omni",
            "Qwen/Qwen2.5-Omni-7B",
            ["--quantization-config", '{"method":"fp8"}'],
            {"quantization_config": {"method": "fp8"}},
            [2048, 2048, 2048],
            0.0,
            [8294],
        ),
        (
            "qwen3_omni",
            "Qwen/Qwen3-Omni-30B-A3B-Instruct",
            ["--dtype", "float16"],
            {"dtype": "float16"},
            [1200, 4096, 65536],
            0.9,
            [2150],
        ),
        ("minicpmo", "openbmb/MiniCPM-o-4_5", [], {"trust_remote_code": True}, [2048, 4096, 65536], 0.0, None),
    ],
    ids=["qwen2.5", "qwen3", "minicpmo"],
)
@pytest.mark.parametrize("thinker_only", [False, True], ids=["full", "thinker"])
def test_batched_text_keeps_model_defaults(
    example_name,
    model_id,
    engine_flags,
    engine_overrides,
    budgets,
    thinker_temperature,
    talker_stop,
    thinker_only,
    monkeypatch,
    tmp_path,
):
    example = import_module(f"examples.offline_inference.{example_name}.end2end")
    monkeypatch.setattr(sys, "argv", ["end2end.py"])
    assert example.parse_args().query_type == ("text" if example_name == "minicpmo" else "use_mixed_modalities")
    input_file = tmp_path / "prompts.txt"
    input_file.write_text(" First?\n\nSecond?\n")
    argv = [
        "end2end.py",
        "-q",
        "text",
        "--txt-prompts",
        str(input_file),
        "--modalities",
        "text",
        "--output-wav",
        str(tmp_path),
    ]
    if not thinker_only:
        argv.extend(engine_flags)
    monkeypatch.setattr(sys, "argv", argv)
    num_stages = 1 if thinker_only else len(budgets)
    engine = Mock(
        spec=offline_multimodal.Omni,
        num_stages=num_stages,
        default_sampling_params_list=[SamplingParams(max_tokens=budget) for budget in budgets[:num_stages]],
    )
    engine.generate.return_value = []
    factory = Mock(return_value=engine)
    monkeypatch.setattr(offline_multimodal, "Omni", factory)
    example.main(example.parse_args())

    kwargs = factory.call_args.kwargs
    assert kwargs["model"] == model_id
    if not thinker_only or example_name == "minicpmo":
        assert {key: kwargs[key] for key in engine_overrides} == engine_overrides
    assert not {"output_wav", "query_type", "txt_prompts", "modalities"}.intersection(kwargs)
    if thinker_only or example_name == "minicpmo":
        assert "dtype" not in kwargs
    prompts, sampling = engine.generate.call_args.args
    assert len(prompts) == 2
    for prompt, question in zip(prompts, ["First?", "Second?"], strict=True):
        assert prompt["prompt"].endswith(f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
        assert prompt["modalities"] == ["text"]
    assert [stage.max_tokens for stage in sampling] == budgets[:num_stages]
    assert sampling[0].temperature == thinker_temperature
    if example_name == "qwen3_omni":
        assert sampling[0].top_k == -1
    if not thinker_only:
        assert (sampling[1].stop_token_ids or None) == talker_stop


def test_modalities_filters_empty_entries_and_rejects_blank():
    parser = offline_multimodal.make_parser("Qwen/Qwen2.5-Omni-7B", ("text",), default_query="text")
    prompts = offline_multimodal.build_prompts(parser.parse_args(["--modalities", "text, "]), "minicpmo")
    assert prompts[0]["modalities"] == ["text"]
    assert not prompts[0]["prompt"].endswith("<|tts_bos|>")
    with pytest.raises(ValueError, match="--modalities"):
        offline_multimodal.build_prompts(parser.parse_args(["--modalities", " , "]), "minicpmo")


@pytest.mark.parametrize("error_source", ["os", "libsndfile"])
def test_audio_save_errors_do_not_skip_stop_profile(error_source, monkeypatch, tmp_path, capsys):
    parser = offline_multimodal.make_parser("Qwen/Qwen2.5-Omni-7B", ("text",), default_query="text")
    args = parser.parse_args(["--enable-profiler", "--output-dir", str(tmp_path)])
    missing_audio = MultimodalCompletionOutput(
        index=0,
        text="",
        token_ids=[],
        cumulative_logprob=None,
        logprobs=None,
        multimodal_output=MultimodalPayload.from_dict({}),
    )
    failing_audio = MultimodalCompletionOutput(
        index=0,
        text="",
        token_ids=[],
        cumulative_logprob=None,
        logprobs=None,
        multimodal_output=MultimodalPayload.from_dict({"audio": torch.zeros(4)}),
    )
    engine = Mock(spec=offline_multimodal.Omni, num_stages=1)
    engine.generate.return_value = [
        OmniRequestOutput(request_id="empty", final_output_type="audio", outputs=[missing_audio]),
        OmniRequestOutput(request_id="fail", final_output_type="audio", outputs=[failing_audio]),
        OmniRequestOutput(
            request_id="after",
            final_output_type="text",
            outputs=[CompletionOutput(index=0, text="next", token_ids=[], cumulative_logprob=None, logprobs=None)],
        ),
    ]
    monkeypatch.setattr(offline_multimodal, "Omni", Mock(return_value=engine))
    if error_source == "os":
        monkeypatch.setattr(offline_multimodal.sf, "write", Mock(side_effect=OSError("disk full")))
    else:
        (tmp_path / "output_fail.wav").mkdir()
    with pytest.raises(OSError, match="output_fail.wav"):
        offline_multimodal.run_multimodal(args, "qwen2_5_omni", [Mock()])
    captured_out = capsys.readouterr().out
    assert "Request ID: empty, produced no audio to save" in captured_out
    assert "Failed writing audio file" in captured_out
    assert (tmp_path / "after.txt").read_text().endswith("next\n")
    engine.start_profile.assert_called_once_with(stages=None)
    engine.stop_profile.assert_called_once_with(stages=None)
    engine.close.assert_called_once()


@pytest.mark.parametrize("sample_rate", [None, 22050])
def test_audio_save_uses_output_sample_rate(sample_rate, monkeypatch, tmp_path):
    parser = offline_multimodal.make_parser("Qwen/Qwen3-Omni-30B-A3B-Instruct", ("text",), default_query="text")
    args = parser.parse_args(["--output-dir", str(tmp_path)])
    audio = MultimodalCompletionOutput(
        index=0,
        text="",
        token_ids=[],
        cumulative_logprob=None,
        logprobs=None,
        multimodal_output=MultimodalPayload(
            tensors={"audio": torch.zeros(8)},
            metadata={"sr": sample_rate} if sample_rate is not None else {},
        ),
    )
    engine = Mock(spec=offline_multimodal.Omni, num_stages=1)
    engine.generate.return_value = [OmniRequestOutput(request_id="req", final_output_type="audio", outputs=[audio])]
    monkeypatch.setattr(offline_multimodal, "Omni", Mock(return_value=engine))
    offline_multimodal.run_multimodal(args, "qwen3_omni_moe", [Mock()])
    info = sf.info(tmp_path / "output_req.wav")
    assert (info.frames, info.samplerate) == (8, sample_rate or 24000)
