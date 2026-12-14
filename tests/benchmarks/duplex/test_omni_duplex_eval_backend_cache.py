# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Backend identity and Live input-unit handling in the standalone DuplexEval CLI."""

import json
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.benchmarks.duplex.test_omni_duplex_eval_session_stats import _sample
from vllm_omni.benchmarks.duplex import omni_duplex_eval_runner as runner

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]


def _write_artifact(root: Path, *, backend: str | None) -> Path:
    output = root / "dev" / "s1.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"sentences": []}), encoding="utf-8")
    meta = {"mix": "question"}
    if backend is not None:
        meta["backend"] = backend
    output.with_name("s1.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return output


def test_cached_backend_defaults_to_realtime_for_legacy_metadata(tmp_path):
    output = _write_artifact(tmp_path, backend=None)
    assert runner._cached_response_backend(output) == runner.BACKEND_REALTIME


async def test_reusing_an_artifact_from_another_backend_fails(tmp_path):
    _write_artifact(tmp_path, backend=runner.BACKEND_REALTIME)
    with pytest.raises(ValueError, match="backend='openai-realtime-duplex', not 'openai-live'"):
        await runner.generate_sample(
            _sample(),
            url="ws://localhost:8000/v1/live/sessions",
            model="test-model",
            ref_audio=None,
            output_root=tmp_path,
            backend=runner.BACKEND_LIVE,
        )


async def test_personaplex_live_is_rejected_before_opening_a_session():
    with pytest.raises(ValueError, match="no output transcripts"):
        await runner.generate_sample(
            _sample(),
            url="ws://localhost:8000/v1/live/sessions",
            model="nvidia/personaplex-7b-v1",
            ref_audio=None,
            output_root="/tmp/never-used",
            backend=runner.BACKEND_LIVE,
        )


async def test_personaplex_live_alias_is_rejected_before_opening_a_session(monkeypatch):
    """A --served-model-name alias resolves to the loaded PersonaPlex checkpoint."""

    def served_root(url, model, additional_headers):
        assert model == "voice"
        return "nvidia/personaplex-7b-v1"

    monkeypatch.setattr(runner, "_served_model_root", served_root)
    with pytest.raises(ValueError, match="no output transcripts"):
        await runner.generate_sample(
            _sample(),
            url="ws://localhost:8000/v1/live/sessions",
            model="voice",
            ref_audio=None,
            output_root="/tmp/never-used",
            backend=runner.BACKEND_LIVE,
        )


def test_live_input_is_padded_to_a_whole_unit():
    # 16 kHz mono PCM16: one 1 s unit is 32,000 bytes.
    assert (
        runner._pad_pcm16_to_whole_units(
            b"\x00" * 32_000,
            1_000,
            bytes_per_sample=2,
            sample_rate_hz=16_000,
        )
        == b"\x00" * 32_000
    )
    # A question shorter than one unit is padded so the server commits it.
    assert (
        len(
            runner._pad_pcm16_to_whole_units(
                b"\x01" * 8_000,
                1_000,
                bytes_per_sample=2,
                sample_rate_hz=16_000,
            )
        )
        == 32_000
    )
    padded = runner._pad_pcm16_to_whole_units(
        b"\x01" * 32_002,
        1_000,
        bytes_per_sample=2,
        sample_rate_hz=16_000,
    )
    assert len(padded) == 64_000
    assert padded[:32_002] == b"\x01" * 32_002
    assert padded[32_002:] == b"\x00" * (64_000 - 32_002)


@pytest.mark.parametrize("export", [False, True])
async def test_cached_response_warns_only_for_audio_export(tmp_path, monkeypatch, export):
    output = _write_artifact(tmp_path, backend=runner.BACKEND_REALTIME)
    output.write_text(json.dumps({"chunks": []}), encoding="utf-8")
    if export:
        monkeypatch.setenv("VLLM_OMNI_DUPLEX_AUDIO_DIR", str(tmp_path / "wav"))
    else:
        monkeypatch.delenv("VLLM_OMNI_DUPLEX_AUDIO_DIR", raising=False)
    warning = Mock()
    monkeypatch.setattr(runner.logger, "warning", warning)
    result = await runner.generate_sample(
        _sample(), url="ws://localhost:8000/v1/realtime", model="test-model", ref_audio=None, output_root=tmp_path
    )
    assert not result.generated
    assert warning.call_count == int(export)
    if export:
        assert "--overwrite" in warning.call_args.args[0]
    assert not (tmp_path / "wav").exists()


def test_export_nonempty_responses_at_negotiated_rate(tmp_path):
    from vllm_omni.clients.realtime import RealtimeEventCollector

    collector = RealtimeEventCollector()
    collector.output_sample_rate_hz = 22050
    collector.response_ids = ["empty", "one", "two/3"]
    collector.response_audio = {"one": [b"ab", b"cd"], "two/3": [b"ef"]}
    runner._persist_response_audio(collector, _sample(), tmp_path)
    assert sorted(p.name for p in (tmp_path / "dev").iterdir()) == ["s1__one.wav", "s1__two%2F3.wav"]
    with wave.open(str(tmp_path / "dev/s1__one.wav"), "rb") as wav:
        assert wav.getframerate() == 22050
        assert wav.readframes(2) == b"abcd"
