# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import base64
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from tests.examples.helpers import EXAMPLES

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _load_end2end(monkeypatch, audio):
    decoder = ModuleType("librosa")
    decoder.__spec__ = importlib.util.spec_from_loader("librosa", loader=None)
    load_audio = Mock(return_value=(audio, 16000))
    monkeypatch.setattr(decoder, "load", load_audio, raising=False)
    monkeypatch.setitem(sys.modules, "librosa", decoder)
    spec = importlib.util.spec_from_file_location(
        "step_audio2_example", EXAMPLES / "offline_inference/step_audio2/end2end.py"
    )
    assert spec is not None and spec.loader is not None
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    return example, load_audio


@pytest.mark.parametrize(
    "question, expected_question",
    [(None, "请记录下你所听到的语音内容。"), ("Transcribe the speech.", "Transcribe the speech.")],
)
def test_asr_uses_native_step_audio2_chat_format(tmp_path, monkeypatch, question, expected_question):
    audio = np.linspace(-0.25, 0.25, 16000, dtype=np.float32)
    example, load_audio = _load_end2end(monkeypatch, audio)

    audio_path = tmp_path / "input.wav"
    audio_path.touch()
    query = example.get_audio_to_text_query(str(audio_path), question=question)
    load_audio.assert_called_once_with(str(audio_path), sr=16000)

    # Match the official StepAudio2.apply_chat_template protocol. The processor
    # expands the single audio placeholder and owns the per-chunk boundaries.
    assert query.inputs["prompt"] == (
        f"<|BOT|>system\n{expected_question}<|EOT|><|BOT|>human\n<audio_patch><|EOT|><|BOT|>assistant\n"
    )
    actual_audio, sample_rate = query.inputs["multi_modal_data"]["audio"]
    np.testing.assert_array_equal(actual_audio, audio)
    assert sample_rate == 16000
    assert query.limit_mm_per_prompt == {"audio": 1}


def test_base_tts_and_think_offline_prompt_builders(tmp_path, monkeypatch):
    audio = np.linspace(-0.25, 0.25, 16000, dtype=np.float32)
    example, _ = _load_end2end(monkeypatch, audio)

    assert example._is_base_checkpoint("stepfun-ai/Step-Audio-2-mini-Base") is True
    assert example._is_base_checkpoint("./models/Step-Audio-2-mini-Base/") is True
    assert example._is_base_checkpoint("stepfun-ai/Step-Audio-2-mini") is False
    assert example._is_base_checkpoint("/data/base_models/Step-Audio-2-mini") is False
    assert example._is_base_checkpoint("stepfun-ai/Step-Audio-2-mini-Think") is False

    base_yaml = tmp_path / "base.yaml"
    base_yaml.write_text("stages:\n  - stage_id: 0\n    hf_overrides:\n      step_audio2_variant: base\n")
    overlay_yaml = tmp_path / "overlay.yaml"
    overlay_yaml.write_text("base_config: base.yaml\nstages:\n  - stage_id: 0\n    tensor_parallel_size: 1\n")
    mini_yaml = tmp_path / "mini.yaml"
    mini_yaml.write_text("stages:\n  - stage_id: 0\n    tensor_parallel_size: 1\n")
    assert example._is_base_checkpoint("/data/my_ckpt", str(base_yaml)) is True
    assert example._is_base_checkpoint("/data/my_ckpt", str(overlay_yaml)) is True
    assert example._is_base_checkpoint("/data/my_ckpt", str(mini_yaml)) is False

    tokenizer = Mock()
    tokenizer.encode.side_effect = [[10, 11], [20, 21], [10, 11], [30, 31]]
    tts_query = example.get_text_to_audio_query(text="hello", tokenizer=tokenizer)
    assert tts_query.inputs == {"prompt_token_ids": [10, 11, 20, 21]}
    default_tts_query = example.get_text_to_audio_query(tokenizer=tokenizer)
    assert default_tts_query.inputs == {"prompt_token_ids": [10, 11, 30, 31]}
    assert tokenizer.encode.call_args_list == [
        call("以自然的语速读出下面的文字。\n", add_special_tokens=False),
        call("hello<tts_start>", add_special_tokens=False),
        call("以自然的语速读出下面的文字。\n", add_special_tokens=False),
        call("你好呀，我是你的AI助手，很高兴认识你！<tts_start>", add_special_tokens=False),
    ]

    with pytest.raises(ValueError, match="Base TTS requires a tokenizer"):
        example.get_text_to_audio_query(text="hello", tokenizer=None)

    tokenizer_loader = Mock()
    omni_cls = Mock()
    monkeypatch.setattr(example.AutoTokenizer, "from_pretrained", tokenizer_loader)
    monkeypatch.setattr(example, "Omni", omni_cls)
    with pytest.raises(ValueError, match="requires a Step-Audio-2-mini-Base checkpoint"):
        example.main(
            SimpleNamespace(
                model="stepfun-ai/Step-Audio-2-mini",
                query_type="text_to_audio",
                max_tokens=None,
                deploy_config=None,
            )
        )
    tokenizer_loader.assert_not_called()
    omni_cls.assert_not_called()

    audio_path = tmp_path / "question.wav"
    audio_path.touch()
    think_query = example.get_think_query(str(audio_path))
    assert think_query.inputs["prompt"].startswith("<|BOT|>system\n")
    assert think_query.inputs["prompt"].endswith(
        "<|EOT|><|BOT|>human\n<audio_patch><|EOT|><|BOT|>assistant\n\n<think>\n"
    )
    assert think_query.limit_mm_per_prompt == {"audio": 1}

    connector_instance = Mock()
    connector_instance.fetch_audio.return_value = (audio, 16000)
    connector_cls = Mock(return_value=connector_instance)
    monkeypatch.setattr(example, "MediaConnector", connector_cls)
    default_think_query = example.get_think_query()
    connector_instance.fetch_audio.assert_called_once_with(example.DEFAULT_THINK_AUDIO_URL)
    assert default_think_query.limit_mm_per_prompt == {"audio": 1}


def _load_online_client():
    spec = importlib.util.spec_from_file_location(
        "step_audio2_online_client",
        EXAMPLES / "online_serving/step_audio2/openai_chat_completion_client.py",
    )
    assert spec is not None and spec.loader is not None
    client_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client_mod)
    return client_mod


def test_offline_resolve_deploy_config_and_think_validation(monkeypatch):
    audio = np.linspace(-0.25, 0.25, 16000, dtype=np.float32)
    example, _ = _load_end2end(monkeypatch, audio)

    assert example._resolve_deploy_config("audio_to_text", None).endswith("step_audio_2_asr.yaml")
    assert example._resolve_deploy_config("think", None).endswith("step_audio_2_think.yaml")
    assert example._resolve_deploy_config("text_to_audio", None).endswith("step_audio_2_base.yaml")
    assert example._resolve_deploy_config("audio_to_audio", None).endswith("step_audio_2.yaml")
    assert example._resolve_deploy_config("think", "/custom/deploy.yaml") == "/custom/deploy.yaml"

    valid_outputs = [
        SimpleNamespace(
            final_output_type="text",
            outputs=[SimpleNamespace(text="reasoning", finish_reason="stop", stop_reason="</think>")],
        )
    ]
    assert example._extract_think_texts(valid_outputs) == ["reasoning"]

    for finish_reason, stop_reason in [("length", None), ("stop", "<|EOT|>")]:
        bad_outputs = [
            SimpleNamespace(
                final_output_type="text",
                outputs=[SimpleNamespace(text="partial", finish_reason=finish_reason, stop_reason=stop_reason)],
            )
        ]
        with pytest.raises(RuntimeError, match="Reasoning did not reach </think>"):
            example._extract_think_texts(bad_outputs)

    empty_outputs = [SimpleNamespace(final_output_type="text", outputs=[])]
    with pytest.raises(RuntimeError, match="Reasoning pass produced an empty output."):
        example._extract_think_texts(empty_outputs)


def test_online_client_defaults_and_think_validation(tmp_path):
    client_mod = _load_online_client()

    assert client_mod.DEFAULT_MODELS["text_to_audio"] == "stepfun-ai/Step-Audio-2-mini"
    assert client_mod.DEFAULT_MODELS["think"] == "stepfun-ai/Step-Audio-2-mini-Think"
    tts_sys = client_mod.get_system_prompt("text_to_audio")
    assert tts_sys["content"][0]["text"] == "以自然的语速读出下面的文字。"
    asr_query = client_mod.get_audio_to_text_query()
    assert asr_query["content"][0]["audio_url"]["url"].endswith("mary_had_lamb.ogg")
    think_query = client_mod.get_think_query()
    assert think_query["content"][0]["audio_url"]["url"] == client_mod.DEFAULT_THINK_AUDIO_URL

    audio_path = tmp_path / "round1.wav"
    audio_path.write_bytes(b"RIFF")
    extra_path = tmp_path / "round2.wav"
    extra_path.write_bytes(b"RIFF")

    args = SimpleNamespace(
        audio_path=str(audio_path),
        extra_audio_paths=[str(extra_path)],
        prompt=None,
        output_dir=str(tmp_path / "out"),
    )

    bad_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=Mock(
                    return_value=SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                finish_reason="length",
                                stop_reason=None,
                                message=SimpleNamespace(content="truncated"),
                            )
                        ]
                    )
                )
            )
        )
    )
    with pytest.raises(RuntimeError, match="Round 0 reasoning did not reach </think>"):
        client_mod.run_think_step_audio2(bad_client, args, "stepfun-ai/Step-Audio-2-mini-Think", 2048)

    recorded_messages: list[list[dict]] = []
    audio_bytes = b"WAVDATA"
    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

    def _fake_create(**kwargs):
        recorded_messages.append([dict(m) for m in kwargs["messages"]])
        call_idx = len(recorded_messages)
        if call_idx in (1, 3):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        stop_reason="</think>",
                        message=SimpleNamespace(content=f"trace-{call_idx}"),
                    )
                ]
            )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    stop_reason=None,
                    message=SimpleNamespace(content=f"reply-{call_idx}", audio=SimpleNamespace(data=audio_b64)),
                )
            ]
        )

    ok_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)))
    client_mod.run_think_step_audio2(ok_client, args, "stepfun-ai/Step-Audio-2-mini-Think", 2048)

    assert len(recorded_messages) == 4
    assert recorded_messages[1][-1]["content"] == "<think>trace-1</think>\n\n<tts_start>"
    assert recorded_messages[2][2] == {"role": "assistant", "content": "reply-2"}
    assert (tmp_path / "out/round_0_audio.wav").read_bytes() == audio_bytes
    assert (tmp_path / "out/round_1_audio.wav").read_bytes() == audio_bytes


def test_run_curl_think_preserves_trailing_newlines_and_uses_default_question(tmp_path):
    if shutil.which("jq") is None:
        pytest.skip("jq is required to test run_curl.sh")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    payloads_dir = tmp_path / "payloads"
    payloads_dir.mkdir()
    counter_file = tmp_path / "count.txt"
    counter_file.write_text("0", encoding="utf-8")

    fake_curl = bin_dir / "curl"
    fake_curl.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
payload=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -d)
      payload="$2"
      shift 2
      ;;
    -X|-H)
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done
count=$(cat "{counter_file}")
count=$((count + 1))
echo "$count" > "{counter_file}"
printf '%s' "$payload" > "{payloads_dir}/req_${{count}}.json"
if [[ "$count" -eq 1 ]]; then
  printf '%s\\n' '{{"choices":[{{"finish_reason":"stop","stop_reason":"</think>","message":{{"content":"reasoning line\\n\\n"}}}}]}}'
else
  printf '%s\\n' '{{"choices":[{{"finish_reason":"stop","stop_reason":null,"message":{{"content":"spoken reply","audio":{{"data":"UklGRg=="}}}}}}]}}'
fi
""",
        encoding="utf-8",
    )
    fake_curl.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    script_path = EXAMPLES / "online_serving/step_audio2/run_curl.sh"
    result = subprocess.run(["bash", str(script_path), "think"], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr

    pass1_payload = json.loads((payloads_dir / "req_1.json").read_text(encoding="utf-8"))
    pass2_payload = json.loads((payloads_dir / "req_2.json").read_text(encoding="utf-8"))
    pass1_url = pass1_payload["messages"][1]["content"][0]["audio_url"]["url"]
    assert "mary_had_lamb" not in pass1_url
    assert pass1_url.startswith("https://raw.githubusercontent.com/stepfun-ai/Step-Audio2/main/assets/")
    assert pass2_payload["messages"][2]["content"] == "<think>reasoning line\n\n</think>\n\n<tts_start>"
