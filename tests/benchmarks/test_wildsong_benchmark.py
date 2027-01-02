# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import io
import sys
import types
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from vllm.benchmarks.serve import TaskType

from benchmarks.music import bench_music
from vllm_omni.benchmarks.data_modules.wildsong_dataset import WildSongBenchDataset, WildSongSampleRequest
from vllm_omni.benchmarks.data_modules.wildsong_eval import score, summarize
from vllm_omni.benchmarks.patch import patch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]


def test_music_wrapper_forwards_https_base_url_with_path(tmp_path: Path, monkeypatch, mocker) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench_music",
            "--model",
            "test-model",
            "--output-dir",
            str(tmp_path / "results"),
            "--host",
            "localhost",
            "--port",
            "8080",
            "--asr-timeout",
            "610.5",
            "--",
            "--base-url",
            "https://music.example/bench",
        ],
    )
    run = mocker.patch.object(bench_music.subprocess, "run", return_value=SimpleNamespace(returncode=0))

    assert bench_music.main() == 0

    run.assert_called_once()
    command = run.call_args.args[0]
    assert command[command.index("--host") + 1] == "localhost"
    assert command[command.index("--port") + 1] == "8080"
    assert command[command.index("--asr-timeout") + 1] == "610.5"
    assert command[-2:] == ["--base-url", "https://music.example/bench"]
    assert command[command.index("--endpoint") + 1] == "/v1/audio/speech"


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_music_wrapper_rejects_invalid_asr_timeout(tmp_path, monkeypatch, capsys, value):
    monkeypatch.setattr(
        sys, "argv", ["bench_music", "--model", "test", "--output-dir", str(tmp_path / "out"), "--asr-timeout", value]
    )
    with pytest.raises(SystemExit):
        bench_music.main()
    assert "--asr-timeout must be a finite positive number" in capsys.readouterr().err


def _wav_bytes(*, frames: int = 2400, rate: int = 24_000) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\0\0" * frames)
    return output.getvalue()


def test_wildsong_dataset_parses_and_expands_candidates(tmp_path: Path) -> None:
    source = tmp_path / "rows.jsonl"
    source.write_text(
        '{"prompt":"[Tags] warm pop [start_of_user_prompt][Verse] hello world[end_of_user_prompt]"}\n',
        encoding="utf-8",
    )
    dataset = WildSongBenchDataset(
        dataset_path=str(source),
        candidates_per_prompt=2,
        output_dir=str(tmp_path / "audio"),
    )

    requests = dataset.sample(None, 1)
    first = cast(WildSongSampleRequest, requests[0])

    assert [cast(WildSongSampleRequest, request).candidate_index for request in requests] == [0, 1]
    assert all(isinstance(request, WildSongSampleRequest) for request in requests)
    assert first.prompt == "[Verse] hello world"
    overrides = first.request_overrides
    assert overrides is not None
    assert overrides == {
        "instructions": "warm pop",
        "stream": False,
        "response_format": "wav",
    }
    assert first.audio_path.endswith("0000.wav")


class _Response:
    status = 200
    headers = {"X-Audio-Truncated": "false"}
    reason = ""

    def __init__(self, body: bytes):
        self.body = body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def read(self) -> bytes:
        return self.body


class _Session:
    def __init__(self, response: _Response):
        self.response = response
        self.payload = None

    def post(self, url, *, json, headers):
        self.payload = json
        return self.response


def test_wildsong_backend_requests_non_streaming_wav_and_saves_audio(tmp_path: Path) -> None:
    audio_path = tmp_path / "song.wav"
    sample = WildSongSampleRequest(
        prompt="lyrics",
        prompt_len=0,
        request_overrides={"instructions": "style", "stream": False, "response_format": "wav"},
        audio_path=str(audio_path),
    )
    request = patch.MixRequestFuncInput(
        prompt=sample.prompt,
        prompt_len=0,
        output_len=0,
        model="m-a-p/YuE2-3B",
        model_name="m-a-p/YuE2-3B",
        api_url="http://localhost:8000/v1/audio/speech",
        extra_body=sample.request_overrides,
    )
    patch._attach_wildsong_to_request_func_input(sample, request)
    session = _Session(_Response(_wav_bytes(frames=4800)))

    backend = patch.ASYNC_REQUEST_FUNCS["music"]
    output = asyncio.run(backend(request, session))

    payload = session.payload
    assert payload is not None
    assert output.success is True
    assert output.audio_duration == pytest.approx(0.2)
    assert output.audio_frames == 4800
    assert output.audio_rtf > 0
    assert output.audio_ttfp == 0.0
    assert payload["stream"] is False
    assert payload["response_format"] == "wav"
    assert payload["instructions"] == "style"
    assert audio_path.read_bytes() == _wav_bytes(frames=4800)


def test_music_benchmark_counts_complete_wav_and_saves_only_measured_audio(tmp_path: Path, mocker) -> None:
    warmup_audio = _wav_bytes(frames=2400)
    measured_audio = _wav_bytes(frames=4800)
    audio_path = tmp_path / "0000.wav"
    session = mocker.MagicMock()
    session.__aenter__.return_value = session

    def post(url, *, json, headers):
        assert json["input"] == "lyrics"
        assert json["instructions"] == "style"
        assert json["stream"] is False
        assert json["response_format"] == "wav"
        if session.post.call_count == 1:
            return _Response(warmup_audio)
        assert not audio_path.exists()
        return _Response(measured_audio)

    session.post.side_effect = post
    mocker.patch.object(patch, "_build_benchmark_session", return_value=session)
    result = asyncio.run(
        patch.benchmark(
            task_type=TaskType.GENERATION,
            endpoint_type="music",
            api_url="http://unused/v1/audio/speech",
            base_url="http://unused",
            model_id="test-model",
            model_name="test-model",
            tokenizer=None,
            input_requests=[
                WildSongSampleRequest(
                    prompt="lyrics",
                    prompt_len=0,
                    request_overrides={"instructions": "style"},
                    audio_path=str(audio_path),
                    output_dir=str(tmp_path),
                )
            ],
            logprobs=None,
            request_rate=float("inf"),
            burstiness=1.0,
            disable_tqdm=True,
            num_warmups=1,
            profile=False,
            selected_percentile_metrics=[],
            selected_percentiles=[50.0],
            ignore_eos=False,
            goodput_config_dict={},
            max_concurrency=1,
            lora_modules=None,
            extra_headers=None,
            extra_body=None,
            ready_check_timeout_sec=0,
        )
    )

    assert session.post.call_count == 2
    assert result["completed"] == result["successful_audio_requests"] == 1
    assert result["num_audio_ttfp_samples"] == 0
    assert audio_path.read_bytes() == measured_audio


@pytest.mark.parametrize("timeout", [None, 610.5])
def test_wildsong_per_uses_lowest_asr_pass_and_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocker, timeout
) -> None:
    audio_a = tmp_path / "a.wav"
    audio_b = tmp_path / "b.wav"
    audio_a.write_bytes(_wav_bytes())
    audio_b.write_bytes(_wav_bytes())
    results = [
        {
            "prompt_id": 0,
            "candidate_index": 0,
            "input": "hello",
            "language": "en",
            "audio": "a.wav",
            "truncated": False,
            "audio_s": 0.1,
            "e2el_s": 0.2,
            "rtf": 2.0,
        },
        {
            "prompt_id": 0,
            "candidate_index": 1,
            "input": "hello",
            "language": "en",
            "audio": "b.wav",
            "truncated": False,
            "audio_s": 0.1,
            "e2el_s": 0.2,
            "rtf": 2.0,
        },
    ]
    transcripts = iter(["wrong words", "hello", "wrong words", "wrong words"])
    monkeypatch.setitem(sys.modules, "g2p_en", types.SimpleNamespace(G2p=lambda: lambda text: text.split()))
    monkeypatch.setitem(
        sys.modules,
        "jiwer",
        cast(
            Any,
            types.SimpleNamespace(
                process_words=lambda reference, hypothesis: SimpleNamespace(
                    wer=0.0 if reference == hypothesis else 1.0,
                    substitutions=0 if reference == hypothesis else 1,
                    deletions=0,
                    insertions=0,
                )
            ),
        ),
    )
    post = mocker.patch("vllm_omni.benchmarks.data_modules.wildsong_eval.httpx.post")
    post.return_value.json.side_effect = [{"text": text} for text in transcripts]

    score(results, tmp_path, asr_repeats=2, asr_timeout=timeout)

    assert [call.kwargs["timeout"] for call in post.call_args_list] == [300.0 if timeout is None else timeout] * 4

    assert results[0]["per"] == 0.0
    assert cast(float, results[1]["per"]) > 0.0
    assert results[0]["selected"] is True
    assert "selected" not in results[1]
    assert summarize(results)["micro_per_en"] == 0.0


def test_wildsong_chinese_phonemes() -> None:
    pytest.importorskip("pypinyin")
    pytest.importorskip("zhconv")

    from vllm_omni.benchmarks.data_modules.wildsong_eval import phonemes

    assert phonemes("[Verse] 你好嗎？", "zh", None) == ["ni3", "hao3", "ma5"]


def test_wildsong_missing_scoring_dependency(monkeypatch, tmp_path: Path, caplog) -> None:
    monkeypatch.setitem(sys.modules, "jiwer", None)
    row = {"audio": "0000.wav", "language": "en"}

    score([row], tmp_path, 1)

    assert "jiwer" in row["scoring_error"]
    install_hint = "pip install 'vllm-omni[dev]'"
    assert install_hint in row["scoring_error"]
    assert install_hint in caplog.text
    assert "per" not in row
