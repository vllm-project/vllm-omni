# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import argparse
import asyncio
import base64
import importlib.util
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

DRIVER_DIR = Path(__file__).resolve().parent
HELPERS_DIR = DRIVER_DIR / "helpers"
DEMO_PATH = HELPERS_DIR / "minicpmo_realtime_duplex_scenarios.py"
EXAMPLE_DEMO_PATH = DRIVER_DIR.parents[2] / "examples/online_serving/minicpmo/realtime_duplex_demo.py"
MULTI_DEMO_PATH = DRIVER_DIR / "run_minicpmo_realtime_duplex_multi_session.py"
PAIR_DEMO_PATH = DRIVER_DIR / "run_minicpmo_realtime_duplex_demo_pair.py"
SOFT_INTERRUPT_DEMO_PATH = DRIVER_DIR / "run_minicpmo_realtime_duplex_soft_interrupt.py"


def _load_demo_module():
    spec = importlib.util.spec_from_file_location("minicpmo_realtime_duplex_demo_test", DEMO_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("audio_type", ["response.output_audio.delta", "response.audio.delta"])
def test_cancelled_audio_is_scoped_to_response_in_a_retained_epoch(audio_type):
    state = _load_demo_module().DemoState()
    state.events = [
        {"type": "response.output_audio.delta", "response_id": "old", "metadata": {"epoch": 0}},
        {"type": "response.done", "response": {"id": "old", "status": "cancelled", "metadata": {"cancelled_epoch": 0}}},
        {"type": "response.output_audio.delta", "response_id": "new", "metadata": {"epoch": 0}},
    ]
    assert state.stale_audio_delta_count() == 0
    state.events.extend(
        [{"type": "session.closed"}, {"type": audio_type, "response_id": "old", "metadata": {"epoch": 0}}]
    )
    assert state.stale_audio_delta_count() == 1


@pytest.mark.parametrize(
    "transcript,valid",
    [
        ("Robin.", True),
        ("The secret word is robin.", True),
        ("Five. Robin.", False),
        ("5, robin", False),
        ("Robin or squirrel.", False),
        ("Squirrel.", False),
    ],
)
def test_interrupted_recall_transcript(transcript, valid):
    from tests.e2e.online_serving.test_minicpmo_4_5_duplex_concurrency import _recalls_own_secret

    assert _recalls_own_secret(transcript, "robin", ("robin", "squirrel")) is valid


def _load_multi_demo_module():
    spec = importlib.util.spec_from_file_location("minicpmo_realtime_duplex_multi_session_test", MULTI_DEMO_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_pair_demo_module():
    spec = importlib.util.spec_from_file_location("minicpmo_realtime_duplex_demo_pair_test", PAIR_DEMO_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_example_demo_module():
    spec = importlib.util.spec_from_file_location(
        "minicpmo_realtime_duplex_example_demo_test",
        EXAMPLE_DEMO_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_soft_interrupt_demo_module():
    spec = importlib.util.spec_from_file_location(
        "minicpmo_realtime_duplex_soft_interrupt_test",
        SOFT_INTERRUPT_DEMO_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_realtime_duplex_multi_session_script_is_directly_executable():
    result = subprocess.run(
        [sys.executable, str(MULTI_DEMO_PATH), "--help"],
        cwd=MULTI_DEMO_PATH.parents[3],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_realtime_duplex_demo_pair_script_is_directly_executable():
    result = subprocess.run(
        [sys.executable, str(PAIR_DEMO_PATH), "--help"],
        cwd=PAIR_DEMO_PATH.parents[3],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_realtime_duplex_soft_interrupt_script_is_directly_executable():
    result = subprocess.run(
        [sys.executable, str(SOFT_INTERRUPT_DEMO_PATH), "--help"],
        cwd=SOFT_INTERRUPT_DEMO_PATH.parents[3],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_realtime_duplex_demo_pair_requires_distinct_inputs_and_outputs(tmp_path):
    demo = _load_pair_demo_module()
    wav_a = tmp_path / "request_a.wav"
    wav_b = tmp_path / "request_b.wav"
    wav_a.write_bytes(b"same")
    wav_b.write_bytes(b"same")

    args = SimpleNamespace(
        input_wav_a=str(wav_a),
        input_wav_b=str(wav_b),
        output_dir_a=str(tmp_path / "session_a"),
        output_dir_b=str(tmp_path / "session_a"),
    )

    with pytest.raises(ValueError, match="output directories must be different"):
        demo._validate_pair_args(args)

    args.output_dir_b = str(tmp_path / "session_b")
    with pytest.raises(ValueError, match="input WAV files must have different content"):
        demo._validate_pair_args(args)


def test_realtime_duplex_demo_pair_launches_demo_processes_concurrently(tmp_path, monkeypatch):
    demo = _load_pair_demo_module()
    fake_demo = tmp_path / "fake_realtime_duplex_demo.py"
    start_log = tmp_path / "starts.log"
    fake_demo.write_text(
        "\n".join(
            [
                "import argparse, json, os, time",
                "from pathlib import Path",
                "parser = argparse.ArgumentParser()",
                "parser.add_argument('--url')",
                "parser.add_argument('--model')",
                "parser.add_argument('--input-wav')",
                "parser.add_argument('--output-dir')",
                "parser.add_argument('--chunk-ms')",
                "parser.add_argument('--timeout-s')",
                "parser.add_argument('--ref-audio')",
                "parser.add_argument('--require-audio', action='store_true')",
                "parser.add_argument('--no-realtime-pacing', action='store_true')",
                "args = parser.parse_args()",
                "if args.ref_audio != os.environ.get('EXPECTED_REF_AUDIO'):",
                "    raise SystemExit(f'unexpected ref audio: {args.ref_audio}')",
                "output = Path(args.output_dir)",
                "output.mkdir(parents=True, exist_ok=True)",
                "response_id = 'resp-' + output.name",
                "with open(os.environ['PAIR_START_LOG'], 'a', encoding='utf-8') as f:",
                "    f.write(f'{output.name} {time.time()}\\n')",
                "time.sleep(0.25)",
                "events = [",
                "    {'type': 'session.created'},",
                "    {'type': 'response.created', 'response': {'id': response_id}},",
                "    {'type': 'response.output_audio.delta', 'response_id': response_id, "
                "'delta': 'AAAA', 'sample_rate_hz': 24000, '_client_received_at_s': 10.1},",
                "    {'type': 'response.output_audio.delta', 'response_id': response_id, "
                "'delta': 'AAAA', 'sample_rate_hz': 24000, '_client_received_at_s': 10.6},",
                "    {'type': 'response.done', 'response_id': response_id},",
                "    {'type': 'session.closed'},",
                "]",
                "Path(output / 'events.jsonl').write_text(",
                "    ''.join(json.dumps(event) + '\\n' for event in events),",
                "    encoding='utf-8',",
                ")",
                "result = {'ok': True, 'response_ids': [response_id], 'audio_bytes': 1, 'output_dir': str(output)}",
                "Path(output / 'result.json').write_text(json.dumps(result), encoding='utf-8')",
                "print(json.dumps(result))",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(demo, "DEMO_PATH", fake_demo)
    monkeypatch.setenv("PAIR_START_LOG", str(start_log))
    monkeypatch.setenv("EXPECTED_REF_AUDIO", str(tmp_path / "ref.wav"))
    wav_a = tmp_path / "request_a.wav"
    wav_b = tmp_path / "request_b.wav"
    wav_a.write_bytes(b"request a")
    wav_b.write_bytes(b"request b")

    result = asyncio.run(
        demo.run_pair(
            SimpleNamespace(
                url="ws://localhost:28889/v1/realtime?duplex=1",
                model="/data/why/MiniCPM-o-4_5",
                input_wav_a=str(wav_a),
                input_wav_b=str(wav_b),
                output_dir_a=str(tmp_path / "duplex_session_a"),
                output_dir_b=str(tmp_path / "duplex_session_b"),
                ref_audio=str(tmp_path / "ref.wav"),
                summary_output=str(tmp_path / "summary.json"),
                chunk_ms=200,
                timeout_s=5.0,
                no_realtime_pacing=False,
                require_audio=True,
                min_audio_deltas_per_session=2,
            )
        )
    )

    starts = [float(line.split()[1]) for line in start_log.read_text(encoding="utf-8").splitlines()]
    assert len(starts) == 2
    assert max(starts) - min(starts) < 0.2
    assert result["ok"] is True
    assert result["input_wavs_distinct"] is True
    assert result["output_dirs_distinct"] is True
    assert result["identity_isolation_ok"] is True
    assert result["response_audio_contract_ok"] is True
    assert {session["audio_delta_count"] for session in result["sessions"]} == {2}
    for session in result["sessions"]:
        assert session["all_audio_deltas_same_response"] is True
        assert session["response_id_nonempty"] is True
        assert session["first_audio_delta_before_done"] is True
        assert len(session["audio_delta_timings"]) == 2


def test_realtime_duplex_demo_pair_omits_ref_audio_for_model_default(monkeypatch):
    demo = _load_pair_demo_module()
    captured: dict[str, object] = {}

    class _FakeProcess:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def _fake_exec(*command, **kwargs):
        captured["command"] = list(command)
        return _FakeProcess()

    monkeypatch.setattr(demo.asyncio, "create_subprocess_exec", _fake_exec)
    monkeypatch.setattr(demo, "_summarize_session", lambda **kwargs: {"ok": True})

    result = asyncio.run(
        demo._run_demo_process(
            label="a",
            args=SimpleNamespace(
                url="ws://127.0.0.1:8099/v1/realtime?duplex=1",
                model="openbmb/MiniCPM-o-4_5",
                chunk_ms=200,
                timeout_s=5.0,
                no_realtime_pacing=False,
                require_audio=False,
                ref_audio=None,
            ),
            input_wav="input.wav",
            output_dir="out",
        )
    )

    command = captured["command"]
    assert isinstance(command, list)
    assert "--ref-audio" not in command
    assert result["ok"] is True


def test_realtime_duplex_demo_pair_rejects_false_green_audio_contract(tmp_path):
    demo = _load_pair_demo_module()
    output = tmp_path / "session"
    output.mkdir()
    response_id = "resp-a"
    events = [
        {"type": "response.created", "response": {"id": response_id}},
        {"type": "response.output_audio.delta", "response_id": response_id, "delta": "AAAA", "sample_rate_hz": 24000},
        {"type": "response.output_audio.delta", "response_id": "resp-other", "delta": "AAAA", "sample_rate_hz": 24000},
        {"type": "response.done", "response_id": response_id},
    ]
    (output / "events.jsonl").write_text(
        "".join(demo.json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )
    (output / "result.json").write_text(
        demo.json.dumps({"ok": True, "response_ids": [response_id], "audio_bytes": 4}),
        encoding="utf-8",
    )

    session = demo._summarize_session(
        label="a",
        input_wav="request.wav",
        output_dir=str(output),
        returncode=0,
        stdout="",
        stderr="",
    )

    assert session["ok"] is False
    assert session["all_audio_deltas_same_response"] is False
    assert session["response_audio_contract_ok"] is False


def test_realtime_duplex_demo_pair_default_requires_multiple_audio_deltas(monkeypatch):
    demo = _load_pair_demo_module()
    monkeypatch.setattr(
        demo.sys,
        "argv",
        [
            "pair.py",
            "--input-wav-a",
            "a.wav",
            "--input-wav-b",
            "b.wav",
            "--output-dir-a",
            "a",
            "--output-dir-b",
            "b",
            "--ref-audio",
            "ref.wav",
        ],
    )

    args = demo.parse_args()

    assert args.ref_audio == "ref.wav"
    assert args.min_audio_deltas_per_session == 2


def test_realtime_duplex_demo_pair_allows_model_default_ref_audio(monkeypatch):
    demo = _load_pair_demo_module()
    monkeypatch.setattr(
        demo.sys,
        "argv",
        [
            "pair.py",
            "--input-wav-a",
            "a.wav",
            "--input-wav-b",
            "b.wav",
            "--output-dir-a",
            "a",
            "--output-dir-b",
            "b",
        ],
    )

    args = demo.parse_args()

    assert args.ref_audio is None


def test_realtime_duplex_soft_interrupt_allows_model_default_ref_audio(monkeypatch):
    demo = _load_soft_interrupt_demo_module()
    monkeypatch.setattr(
        demo.sys,
        "argv",
        [
            "soft.py",
            "--input-wav",
            "input.wav",
            "--output-dir",
            "out",
        ],
    )

    args = demo.parse_args()

    assert args.ref_audio is None


def test_realtime_duplex_soft_interrupt_accepts_explicit_ref_audio(monkeypatch):
    demo = _load_soft_interrupt_demo_module()
    monkeypatch.setattr(
        demo.sys,
        "argv",
        [
            "soft.py",
            "--input-wav",
            "input.wav",
            "--output-dir",
            "out",
            "--ref-audio",
            "ref.wav",
        ],
    )

    args = demo.parse_args()

    assert args.ref_audio == "ref.wav"
    assert args.validation_mode == "model-policy"
    assert args.temperature is None


def test_realtime_duplex_soft_interrupt_response_required_defaults_temperature(tmp_path, monkeypatch):
    demo = _load_soft_interrupt_demo_module()
    input_wav = tmp_path / "input.wav"
    with wave.open(str(input_wav), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(b"\x00\x00" * 320)
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    captured: dict[str, object] = {}

    class _FakeProcess:
        returncode = 0

        async def communicate(self):
            return b'{"ok": true}', b""

        def kill(self):
            return None

    async def _fake_exec(*command, **kwargs):
        captured["command"] = list(command)
        return _FakeProcess()

    monkeypatch.setattr(demo.asyncio, "create_subprocess_exec", _fake_exec)
    monkeypatch.setattr(
        demo,
        "summarize_artifacts",
        lambda **kwargs: {"ok": True, "returncode": 0},
    )

    result = asyncio.run(
        demo.run_soft_interrupt(
            SimpleNamespace(
                url="ws://127.0.0.1:8099/v1/realtime?duplex=1",
                model="openbmb/MiniCPM-o-4_5",
                input_wav=str(input_wav),
                ref_audio=None,
                output_dir=str(output_dir),
                summary_output=None,
                chunk_ms=200,
                timeout_s=5.0,
                require_audio=True,
                no_realtime_pacing=False,
                validation_mode="response-required",
                temperature=None,
                min_responses=2,
                min_audio_deltas_per_response=2,
                input_sha256=None,
                expect_followup_response_substring=None,
            )
        )
    )

    command = captured["command"]
    assert isinstance(command, list)
    assert "--ref-audio" not in command
    assert "--temperature" in command
    assert command[command.index("--temperature") + 1] == "0.0"
    assert result["ok"] is True


def test_realtime_duplex_soft_interrupt_response_required_needs_bound_fixture(monkeypatch):
    demo = _load_soft_interrupt_demo_module()
    monkeypatch.setattr(
        demo.sys,
        "argv",
        [
            "soft.py",
            "--input-wav",
            "input.wav",
            "--output-dir",
            "out",
            "--ref-audio",
            "ref.wav",
            "--validation-mode",
            "response-required",
        ],
    )

    with pytest.raises(SystemExit):
        demo.parse_args()


def test_realtime_duplex_soft_interrupt_rejects_input_checksum_mismatch(tmp_path):
    demo = _load_soft_interrupt_demo_module()
    input_wav = tmp_path / "input.wav"
    input_wav.write_bytes(b"two-turn fixture")

    with pytest.raises(ValueError, match="input WAV SHA256 mismatch"):
        demo._validate_input_sha256(input_wav, "0" * 64)


def test_realtime_duplex_soft_interrupt_accepts_multi_delta_handoff_sequence(tmp_path):
    demo = _load_soft_interrupt_demo_module()
    output = tmp_path / "soft_interrupt"
    output.mkdir()
    first_response_id = "resp-first"
    second_response_id = "resp-second"
    events = [
        {"type": "response.listen", "_client_received_at_s": 1.0},
        {"type": "response.created", "response": {"id": first_response_id}, "_client_received_at_s": 2.0},
        {"type": "response.speak", "response_id": first_response_id, "_client_received_at_s": 2.0},
        {
            "type": "response.output_audio.delta",
            "response_id": first_response_id,
            "delta": "AAAA",
            "_client_received_at_s": 2.1,
        },
        {
            "type": "response.output_audio_transcript.delta",
            "response_id": first_response_id,
            "delta": "中国古代四大发明",
            "_client_received_at_s": 2.1,
        },
        {
            "type": "response.output_audio.delta",
            "response_id": first_response_id,
            "delta": "AAAA",
            "_client_received_at_s": 2.6,
        },
        {
            "type": "response.output_audio_transcript.delta",
            "response_id": first_response_id,
            "delta": "是造纸术。",
            "_client_received_at_s": 2.6,
        },
        {"type": "response.done", "response_id": first_response_id, "_client_received_at_s": 3.0},
        {"type": "response.created", "response": {"id": second_response_id}, "_client_received_at_s": 4.0},
        {"type": "response.speak", "response_id": second_response_id, "_client_received_at_s": 4.0},
        {
            "type": "response.output_audio.delta",
            "response_id": second_response_id,
            "delta": "AAAA",
            "_client_received_at_s": 4.1,
        },
        {
            "type": "response.output_audio_transcript.delta",
            "response_id": second_response_id,
            "delta": "一加一等于",
            "_client_received_at_s": 4.1,
        },
        {
            "type": "response.output_audio.delta",
            "response_id": second_response_id,
            "delta": "AAAA",
            "_client_received_at_s": 4.6,
        },
        {
            "type": "response.output_audio_transcript.delta",
            "response_id": second_response_id,
            "delta": "二。",
            "_client_received_at_s": 4.6,
        },
        {"type": "response.done", "response_id": second_response_id, "_client_received_at_s": 5.0},
        {"type": "response.listen", "_client_received_at_s": 5.2},
        {"type": "input_audio_buffer.committed", "_client_received_at_s": 6.0},
        {"type": "response.listen", "_client_received_at_s": 6.1},
    ]
    (output / "events.jsonl").write_text(
        "".join(demo.json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )
    (output / "result.json").write_text(
        demo.json.dumps({"ok": True, "response_ids": [first_response_id, second_response_id]}),
        encoding="utf-8",
    )

    summary = demo.summarize_artifacts(
        output_dir=output,
        validation_mode="response-required",
        min_responses=2,
        min_audio_deltas_per_response=2,
        expect_followup_response_substring="一加一等于二",
    )

    assert summary["ok"] is True
    assert summary["listen_between_responses"] is False
    assert summary["second_response_before_final_commit"] is True
    assert summary["final_listen_after_commit"] is True
    assert summary["response_audio_contract_ok"] is True
    assert summary["response_summaries"][0]["audio_delta_count"] == 2
    assert summary["response_summaries"][1]["transcript"] == "一加一等于二。"


def test_realtime_duplex_soft_interrupt_accepts_followup_done_after_commit(tmp_path):
    """A follow-up response can drain a residual model unit past the final commit.

    Sequence: ``r1.done -> listen -> r2.created -> ... -> commit -> r2.done -> listen``.

    The globally-last ``response.done`` (r2) lands *after* the commit, so anchoring
    ``listen_after_response_before_commit`` on it leaves the ``(last_done, commit)``
    interval empty and fails the contract even though the turn yielded the floor
    correctly. The check must anchor on the last done strictly before the commit
    (r1.done), with the listen at 3.1 s satisfying the sandwich.
    """
    demo = _load_soft_interrupt_demo_module()
    output = tmp_path / "soft_interrupt_residual_drain"
    output.mkdir()
    first_response_id = "resp-first"
    second_response_id = "resp-second"
    events = [
        {"type": "response.listen", "_client_received_at_s": 1.0},
        {"type": "response.created", "response": {"id": first_response_id}, "_client_received_at_s": 2.0},
        {"type": "response.speak", "response_id": first_response_id, "_client_received_at_s": 2.0},
        {
            "type": "response.output_audio.delta",
            "response_id": first_response_id,
            "delta": "AAAA",
            "_client_received_at_s": 2.1,
        },
        {
            "type": "response.output_audio_transcript.delta",
            "response_id": first_response_id,
            "delta": "中国古代四大发明",
            "_client_received_at_s": 2.1,
        },
        {
            "type": "response.output_audio.delta",
            "response_id": first_response_id,
            "delta": "AAAA",
            "_client_received_at_s": 2.6,
        },
        {
            "type": "response.output_audio_transcript.delta",
            "response_id": first_response_id,
            "delta": "是造纸术。",
            "_client_received_at_s": 2.6,
        },
        {"type": "response.done", "response_id": first_response_id, "_client_received_at_s": 3.0},
        {"type": "response.listen", "_client_received_at_s": 3.1},
        {"type": "response.created", "response": {"id": second_response_id}, "_client_received_at_s": 3.5},
        {"type": "response.speak", "response_id": second_response_id, "_client_received_at_s": 3.5},
        {
            "type": "response.output_audio.delta",
            "response_id": second_response_id,
            "delta": "AAAA",
            "_client_received_at_s": 3.6,
        },
        {
            "type": "response.output_audio_transcript.delta",
            "response_id": second_response_id,
            "delta": "一加一等于",
            "_client_received_at_s": 3.6,
        },
        {
            "type": "response.output_audio.delta",
            "response_id": second_response_id,
            "delta": "AAAA",
            "_client_received_at_s": 3.7,
        },
        {
            "type": "response.output_audio_transcript.delta",
            "response_id": second_response_id,
            "delta": "二。",
            "_client_received_at_s": 3.7,
        },
        # The final commit lands while the follow-up response is still draining.
        {"type": "input_audio_buffer.committed", "_client_received_at_s": 4.0},
        {"type": "response.done", "response_id": second_response_id, "_client_received_at_s": 4.5},
        {"type": "response.listen", "_client_received_at_s": 4.6},
    ]
    (output / "events.jsonl").write_text(
        "".join(demo.json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )
    (output / "result.json").write_text(
        demo.json.dumps({"ok": True, "response_ids": [first_response_id, second_response_id]}),
        encoding="utf-8",
    )

    summary = demo.summarize_artifacts(
        output_dir=output,
        validation_mode="response-required",
        min_responses=2,
        min_audio_deltas_per_response=2,
        expect_followup_response_substring="一加一等于二",
    )

    assert summary["ok"] is True
    # Anchored on r1.done (the last done before the commit), not the late r2.done.
    assert summary["listen_after_response_before_commit"] is True
    # listen_after_last_done still keys off the globally-last done, hence the final listen.
    assert summary["listen_after_last_done"] is True
    assert summary["final_listen_after_commit"] is True
    assert summary["second_response_before_final_commit"] is True
    assert summary["followup_response_transcript_ok"] is True
    assert summary["response_summaries"][1]["transcript"] == "一加一等于二。"


def test_realtime_duplex_soft_interrupt_model_policy_accepts_single_response(tmp_path):
    demo = _load_soft_interrupt_demo_module()
    output = tmp_path / "model_policy"
    output.mkdir()
    response_id = "resp-only"
    events = [
        {"type": "response.listen", "_client_received_at_s": 1.0},
        {"type": "response.created", "response": {"id": response_id}, "_client_received_at_s": 2.0},
        {
            "type": "response.output_audio.delta",
            "response_id": response_id,
            "delta": "AAAA",
            "_client_received_at_s": 2.1,
        },
        {
            "type": "response.output_audio.delta",
            "response_id": response_id,
            "delta": "AAAA",
            "_client_received_at_s": 2.15,
        },
        {"type": "response.done", "response_id": response_id, "_client_received_at_s": 2.2},
        {"type": "response.listen", "_client_received_at_s": 2.3},
        {"type": "input_audio_buffer.committed", "_client_received_at_s": 3.0},
        {"type": "response.listen", "_client_received_at_s": 3.1},
    ]
    (output / "events.jsonl").write_text(
        "".join(demo.json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )
    (output / "result.json").write_text(
        demo.json.dumps({"ok": True, "response_ids": [response_id]}),
        encoding="utf-8",
    )

    summary = demo.summarize_artifacts(
        output_dir=output,
        validation_mode="model-policy",
        min_responses=2,
        min_audio_deltas_per_response=2,
        expect_followup_response_substring=None,
    )

    assert summary["ok"] is True
    assert summary["validation_mode"] == "model-policy"
    assert summary["enough_responses"] is True
    assert summary["response_before_final_commit"] is True
    assert summary["listen_after_response_before_commit"] is True


def test_realtime_duplex_soft_interrupt_model_policy_accepts_commit_during_speak(tmp_path):
    demo = _load_soft_interrupt_demo_module()
    output = tmp_path / "model_policy_commit_during_speak"
    output.mkdir()
    response_id = "resp-long"
    events = [
        {"type": "response.listen", "_client_received_at_s": 1.0},
        {"type": "response.created", "response": {"id": response_id}, "_client_received_at_s": 2.0},
        {
            "type": "response.output_audio.delta",
            "response_id": response_id,
            "delta": "AAAA",
            "_client_received_at_s": 2.1,
        },
        {
            "type": "response.output_audio.delta",
            "response_id": response_id,
            "delta": "AAAA",
            "_client_received_at_s": 2.2,
        },
        {"type": "input_audio_buffer.committed", "_client_received_at_s": 3.0},
        {
            "type": "response.output_audio.delta",
            "response_id": response_id,
            "delta": "AAAA",
            "_client_received_at_s": 4.0,
        },
        {"type": "response.done", "response_id": response_id, "_client_received_at_s": 5.0},
    ]
    (output / "events.jsonl").write_text(
        "".join(demo.json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )
    (output / "result.json").write_text(
        demo.json.dumps({"ok": True, "response_ids": [response_id]}),
        encoding="utf-8",
    )

    summary = demo.summarize_artifacts(
        output_dir=output,
        validation_mode="model-policy",
        min_responses=1,
        min_audio_deltas_per_response=2,
        expect_followup_response_substring=None,
    )

    assert summary["ok"] is True
    assert summary["response_before_final_commit"] is True
    assert summary["listen_after_response_before_commit"] is False
    assert summary["final_listen_after_commit"] is False


def test_realtime_duplex_soft_interrupt_response_required_rejects_single_response(tmp_path):
    demo = _load_soft_interrupt_demo_module()
    output = tmp_path / "response_required"
    output.mkdir()
    response_id = "resp-only"
    events = [
        {"type": "response.listen", "_client_received_at_s": 1.0},
        {"type": "response.created", "response": {"id": response_id}, "_client_received_at_s": 2.0},
        {
            "type": "response.output_audio.delta",
            "response_id": response_id,
            "delta": "AAAA",
            "_client_received_at_s": 2.1,
        },
        {
            "type": "response.output_audio.delta",
            "response_id": response_id,
            "delta": "AAAA",
            "_client_received_at_s": 2.15,
        },
        {"type": "response.done", "response_id": response_id, "_client_received_at_s": 2.2},
        {"type": "response.listen", "_client_received_at_s": 2.3},
        {"type": "input_audio_buffer.committed", "_client_received_at_s": 3.0},
        {"type": "response.listen", "_client_received_at_s": 3.1},
    ]
    (output / "events.jsonl").write_text(
        "".join(demo.json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )
    (output / "result.json").write_text(
        demo.json.dumps({"ok": True, "response_ids": [response_id]}),
        encoding="utf-8",
    )

    summary = demo.summarize_artifacts(
        output_dir=output,
        validation_mode="response-required",
        min_responses=2,
        min_audio_deltas_per_response=2,
        expect_followup_response_substring="一加一等于二",
    )

    assert summary["ok"] is False
    assert summary["enough_responses"] is False


def test_realtime_duplex_soft_interrupt_reports_text_expectation_without_gating(tmp_path):
    demo = _load_soft_interrupt_demo_module()
    output = tmp_path / "second_response_text"
    output.mkdir()
    first_response_id = "resp-first"
    second_response_id = "resp-second"
    events = [
        {"type": "response.listen", "_client_received_at_s": 1.0},
        {"type": "response.created", "response": {"id": first_response_id}, "_client_received_at_s": 2.0},
        {
            "type": "response.output_audio.delta",
            "response_id": first_response_id,
            "delta": "AAAA",
            "_client_received_at_s": 2.1,
        },
        {
            "type": "response.output_audio.delta",
            "response_id": first_response_id,
            "delta": "AAAA",
            "_client_received_at_s": 2.2,
        },
        {
            "type": "response.output_audio_transcript.delta",
            "response_id": first_response_id,
            "delta": "一加一等于二",
            "_client_received_at_s": 2.2,
        },
        {"type": "response.done", "response_id": first_response_id, "_client_received_at_s": 2.3},
        {"type": "response.listen", "_client_received_at_s": 2.4},
        {"type": "response.created", "response": {"id": second_response_id}, "_client_received_at_s": 3.0},
        {
            "type": "response.output_audio.delta",
            "response_id": second_response_id,
            "delta": "AAAA",
            "_client_received_at_s": 3.1,
        },
        {
            "type": "response.output_audio.delta",
            "response_id": second_response_id,
            "delta": "AAAA",
            "_client_received_at_s": 3.2,
        },
        {
            "type": "response.output_audio_transcript.delta",
            "response_id": second_response_id,
            "delta": "不知道",
            "_client_received_at_s": 3.2,
        },
        {"type": "response.done", "response_id": second_response_id, "_client_received_at_s": 3.3},
        {"type": "response.listen", "_client_received_at_s": 3.4},
        {"type": "input_audio_buffer.committed", "_client_received_at_s": 4.0},
        {"type": "response.listen", "_client_received_at_s": 4.1},
    ]
    (output / "events.jsonl").write_text(
        "".join(demo.json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )
    (output / "result.json").write_text(
        demo.json.dumps({"ok": True, "response_ids": [first_response_id, second_response_id]}),
        encoding="utf-8",
    )

    summary = demo.summarize_artifacts(
        output_dir=output,
        validation_mode="response-required",
        min_responses=2,
        min_audio_deltas_per_response=2,
        expect_followup_response_substring="一加一等于二",
    )

    assert summary["ok"] is True
    assert summary["followup_response_transcript_ok"] is True
    assert summary["followup_response_transcript_expectation_ok"] is False

    events = [
        event
        for event in events
        if event.get("response_id") != second_response_id or event["type"] != "response.output_audio_transcript.delta"
    ]
    (output / "events.jsonl").write_text(
        "".join(demo.json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )
    missing_transcript_summary = demo.summarize_artifacts(
        output_dir=output,
        validation_mode="response-required",
        min_responses=2,
        min_audio_deltas_per_response=2,
        expect_followup_response_substring="一加一等于二",
    )

    assert missing_transcript_summary["ok"] is False
    assert missing_transcript_summary["followup_response_transcript_ok"] is False


def test_realtime_duplex_multi_session_resume_url_disables_autostart():
    demo = _load_multi_demo_module()

    url = demo._with_resume_mode("ws://localhost:8113/v1/realtime?duplex=1&model=openbmb%2FMiniCPM-o-4_5")

    query = parse_qs(urlsplit(url).query)
    assert query["model"] == ["openbmb/MiniCPM-o-4_5"]
    assert query["resume"] == ["1"]


def test_realtime_duplex_multi_session_rejects_cross_session_response_identity():
    demo = _load_multi_demo_module()

    assert demo._validate_identity_isolation(
        [
            {"completed_response_ids": ["resp-a"]},
            {"completed_response_ids": ["resp-b"]},
        ]
    )
    assert not demo._validate_identity_isolation(
        [
            {"completed_response_ids": ["resp-shared"]},
            {"completed_response_ids": ["resp-shared"]},
        ]
    )


def test_realtime_duplex_multi_session_rejects_overlapping_expected_tokens(monkeypatch, capsys):
    demo = _load_multi_demo_module()
    monkeypatch.setattr(
        demo.sys,
        "argv",
        [
            "multi.py",
            "--sessions",
            "2",
            "--input-wav",
            "fallback.wav",
            "--session-input-wav",
            "a.wav",
            "--session-input-wav",
            "b.wav",
            "--session-expected-token",
            "cat",
            "--session-expected-token",
            "cater",
        ],
    )

    with pytest.raises(SystemExit):
        demo.parse_args()

    assert "must not overlap after normalization" in capsys.readouterr().err


def test_realtime_duplex_multi_session_reads_nested_terminal_identity():
    demo = _load_multi_demo_module()

    assert demo._event_session_id({"type": "session.heartbeat_ack", "session_id": "sid"}) == "sid"
    assert (
        demo._event_session_id({"type": "session.closed", "event": {"type": "session.closed", "session_id": "sid"}})
        == "sid"
    )


def test_realtime_duplex_synchronized_start_gate_releases_all_participants():
    demo = _load_multi_demo_module()

    async def exercise():
        gate = demo._SynchronizedStartGate(3, timeout_s=0.5)
        released = []

        async def participant(index):
            await gate.wait()
            released.append(index)

        await asyncio.wait_for(
            asyncio.gather(*(participant(index) for index in range(3))),
            timeout=1.0,
        )
        return released

    assert set(asyncio.run(exercise())) == {0, 1, 2}


def test_realtime_duplex_synchronized_start_gate_aborts_waiters_on_failure(monkeypatch):
    demo = _load_multi_demo_module()

    async def fake_run_demo(args):
        if args.fail:
            raise RuntimeError("session creation failed")
        await args.start_barrier.wait()
        return {"ok": True}

    monkeypatch.setattr(demo, "run_demo", fake_run_demo)

    async def exercise():
        gate = demo._SynchronizedStartGate(2, timeout_s=0.5)
        return await asyncio.wait_for(
            asyncio.gather(
                demo._run_demo_with_start_gate(SimpleNamespace(start_barrier=gate, fail=True)),
                demo._run_demo_with_start_gate(SimpleNamespace(start_barrier=gate, fail=False)),
                return_exceptions=True,
            ),
            timeout=1.0,
        )

    failed, aborted = asyncio.run(exercise())
    assert isinstance(failed, RuntimeError)
    assert str(failed) == "session creation failed"
    assert isinstance(aborted, RuntimeError)
    assert "synchronized start aborted" in str(aborted)
    assert "session creation failed" in str(aborted)


def test_realtime_duplex_synchronized_start_gate_has_bounded_wait():
    demo = _load_multi_demo_module()

    async def exercise():
        gate = demo._SynchronizedStartGate(2, timeout_s=0.01)
        await gate.wait()

    with pytest.raises(TimeoutError, match=r"1/2 sessions ready"):
        asyncio.run(exercise())


def test_realtime_duplex_demo_resolves_distinct_turn_inputs():
    demo = _load_demo_module()
    primary = Path("first.wav")

    assert demo._turn_input_paths(primary, [], turns=3) == [primary, primary, primary]
    assert demo._turn_input_paths(primary, ["second.wav", "third.wav"], turns=3) == [
        primary,
        Path("second.wav"),
        Path("third.wav"),
    ]
    with pytest.raises(ValueError, match="one --turn-input-wav"):
        demo._turn_input_paths(primary, ["second.wav"], turns=3)


def test_realtime_duplex_demo_url_carries_no_model_opt_in_or_session_id():
    demo = _load_demo_module()

    url = demo._url_with_model(
        "ws://localhost:8099/v1/realtime?duplex=1",
        "openbmb/MiniCPM-o-4_5",
    )

    query = parse_qs(urlsplit(url).query)
    assert query["duplex"] == ["1"]
    assert "native_duplex" not in query
    assert "session_id" not in query


def test_realtime_duplex_demo_session_update_leaves_session_id_to_the_server():
    demo = _load_demo_module()

    event = demo._session_update_event(
        SimpleNamespace(
            model="openbmb/MiniCPM-o-4_5",
            output_audio_format="pcm16",
            short_ack_ms=1200,
            session_id="reopen-e2e",
        )
    )

    assert event["type"] == "session.update"
    assert "session_id" not in event
    assert "session_id" not in event["session"]
    assert "native_duplex" not in event["session"]["extra_body"]


def test_realtime_duplex_demo_response_required_uses_deterministic_sampling():
    demo = _load_demo_module()

    event = demo._session_update_event(
        SimpleNamespace(
            model="openbmb/MiniCPM-o-4_5",
            output_audio_format="pcm16",
            short_ack_ms=1200,
            session_id=None,
            validation_mode="response-required",
            temperature=None,
        )
    )

    assert event["session"]["temperature"] == 0.0


def test_realtime_duplex_demo_model_policy_preserves_default_sampling():
    demo = _load_demo_module()

    event = demo._session_update_event(
        SimpleNamespace(
            model="openbmb/MiniCPM-o-4_5",
            output_audio_format="pcm16",
            short_ack_ms=1200,
            session_id=None,
            validation_mode="model-policy",
            temperature=None,
        )
    )

    assert "temperature" not in event["session"]


def test_realtime_duplex_demo_resolves_explicit_turn_durations():
    demo = _load_demo_module()

    assert demo._turn_durations([], turns=3, first_turn_ms=3000) == [3000, 1200, 1200]
    assert demo._turn_durations([0, 900, 1500], turns=3, first_turn_ms=3000) == [None, 900, 1500]
    with pytest.raises(ValueError, match="one --turn-duration-ms"):
        demo._turn_durations([0, 900], turns=3, first_turn_ms=3000)
    with pytest.raises(ValueError, match="non-negative"):
        demo._turn_durations([0, -1, 900], turns=3, first_turn_ms=3000)


def test_realtime_duplex_demo_resolves_transcript_labels_for_requested_turns():
    demo = _load_demo_module()

    assert demo._turn_transcripts("first", turns=1) == ["first"]
    assert demo._turn_transcripts("first", turns=4) == ["first", "继续", "再说一次", "turn-4"]


def test_realtime_duplex_demo_reports_playback_progress_before_done():
    demo = _load_demo_module()
    state = demo.DemoState()
    stop = asyncio.Event()
    progress = []

    class FakeWebSocket:
        # A later response can have a smaller cursor than the previous one.
        chunks = iter([("first", 400), ("first", 900), ("second", 300)])

        async def recv(self):
            chunk = next(self.chunks, None)
            if chunk is None:
                stop.set()
                return demo.json.dumps({"type": "response.done", "response": {"id": "second"}})
            response_id, sent_ms = chunk
            return demo.json.dumps(
                {
                    "type": "response.output_audio.delta",
                    "response_id": response_id,
                    "delta": "YQ==",
                    "metadata": {"playback": {"sent_ms": sent_ms}},
                }
            )

        async def send(self, payload):
            ack = demo.json.loads(payload)
            assert not state.response_done(ack["response_id"])
            assert ack["type"] == "playback.ack"
            assert ack["item_id"] == f"item_{ack['response_id']}"
            assert ack["committed_ms"] == 0
            progress.append((ack["response_id"], ack["played_ms"]))

    asyncio.run(demo._reader(FakeWebSocket(), state, stop))
    assert progress == [("first", 400), ("first", 900), ("second", 300)]


def test_realtime_duplex_demo_reads_response_playback_cursor():
    demo = _load_demo_module()
    state = demo.DemoState()
    state.add(
        {
            "type": "response.done",
            "response_id": "resp-1",
            "response": {
                "id": "resp-1",
                "metadata": {
                    "playback": {
                        "sent_ms": 27920,
                        "played_ms": 0,
                    }
                },
            },
        }
    )

    assert state.response_playback_sent_ms("resp-1") == 27920


def test_realtime_duplex_demo_partitions_timing_by_response_identity():
    demo = _load_demo_module()
    state = demo.DemoState()
    state.input_commit_sent_at_s.extend((9.9, 19.9))
    for response_id, created_at_s, audio_at_s, token_count in (
        ("resp-1", 10.0, 10.1, 3),
        ("resp-2", 20.0, 20.2, 5),
    ):
        state.add(
            {"type": "response.created", "response": {"id": response_id}},
            received_at_s=created_at_s,
        )
        state.add(
            {
                "type": "response.output_audio.delta",
                "response_id": response_id,
                "delta": base64.b64encode(b"audio").decode("ascii"),
                "metadata": {
                    "audio_duration_ms": 80,
                    "vllm_omni": {
                        "stage_metrics": {
                            "0": {
                                "num_tokens_out": token_count,
                                "vllm_itls_ms": [10.0],
                            }
                        }
                    },
                },
            },
            received_at_s=audio_at_s,
        )
        state.add(
            {
                "type": "response.output_audio_transcript.delta",
                "response_id": response_id,
                "delta": "audio",
            },
            received_at_s=created_at_s + 0.05,
        )

    timings = state.response_timing_summaries()
    requests = state.session_request_metrics(session_id="seed-tts-session")
    session_metrics = state.session_metric_summary(session_id="seed-tts-session")

    assert timings["resp-1"]["stage0_tokens"]["output_token_count"] == 3
    assert timings["resp-1"]["audio_output"]["response_created_to_first_audio_ms"] == 100.0
    assert timings["resp-1"]["audio_output"]["commit_to_first_audio_ms"] == 200.0
    assert timings["resp-2"]["stage0_tokens"]["output_token_count"] == 5
    assert timings["resp-2"]["audio_output"]["response_created_to_first_audio_ms"] == 200.0
    assert timings["resp-2"]["audio_output"]["commit_to_first_audio_ms"] == 300.0
    assert requests == [
        {
            "session_id": "seed-tts-session",
            "request_index": 0,
            "response_id": "resp-1",
            "ttft_ms": 150.0,
            "ttfp_ms": 200.0,
            "rtf": 2.5,
            "audio_generation_ms": 200.0,
            "audio_duration_ms": 80.0,
            "source": "client_monotonic_receive",
            "measurement_origin": {
                "ttft": "input_audio_buffer.commit client send to first non-empty text delta",
                "ttfp": "input_audio_buffer.commit client send to first audio packet",
                "rtf": "commit-to-last-audio receive time divided by emitted audio duration",
                "tpot": "Stage-0 engine mean time per output token",
            },
            "tpot_ms": None,
        },
        {
            "session_id": "seed-tts-session",
            "request_index": 1,
            "response_id": "resp-2",
            "ttft_ms": 150.0,
            "ttfp_ms": 300.0,
            "rtf": 3.75,
            "audio_generation_ms": 300.0,
            "audio_duration_ms": 80.0,
            "source": "client_monotonic_receive",
            "measurement_origin": {
                "ttft": "input_audio_buffer.commit client send to first non-empty text delta",
                "ttfp": "input_audio_buffer.commit client send to first audio packet",
                "rtf": "commit-to-last-audio receive time divided by emitted audio duration",
                "tpot": "Stage-0 engine mean time per output token",
            },
            "tpot_ms": None,
        },
    ]
    assert session_metrics == {
        "session_id": "seed-tts-session",
        "audio_turn_count": 2,
        "ttft_ms": {"count": 2, "mean": 150.0, "p50": 150.0, "p99": 150.0},
        "ttfp_ms": {"count": 2, "mean": 250.0, "p50": 200.0, "p99": 300.0},
        "rtf": {"count": 2, "mean": 3.125, "p50": 2.5, "p99": 3.75},
    }


def test_realtime_duplex_demo_model_policy_accepts_one_listen_per_streamed_turn():
    demo = _load_demo_module()
    state = demo.DemoState()
    state.add({"type": "session.created"})
    for turn in range(3):
        state.add({"type": "input_audio_buffer.speech_started", "turn": turn})
        state.add(
            {
                "type": "response.listen",
                "response": {
                    "status": "listening",
                    "metadata": {"model_listen": True},
                },
            }
        )
        state.add({"type": "input_audio_buffer.committed", "turn": turn})

    assert state.model_policy_event_order_ok(expected_turns=3)


def test_realtime_duplex_demo_model_policy_accepts_continuous_input_without_commits():
    demo = _load_demo_module()
    state = demo.DemoState()
    state.add({"type": "session.created"})
    state.add({"type": "input_audio_buffer.speech_started"})
    for _ in range(3):
        state.add(
            {
                "type": "response.listen",
                "response": {"metadata": {"model_listen": True}},
            }
        )

    assert not state.model_policy_event_order_ok(expected_turns=3)
    assert state.model_policy_event_order_ok(expected_turns=3, require_input_commit=False)


def test_realtime_duplex_demo_distinguishes_late_and_missing_commit():
    demo = _load_demo_module()
    state = demo.DemoState()
    response_id = "resp-1"
    item_id = f"item_{response_id}"
    for event in (
        {"type": "session.created"},
        {"type": "response.created", "response_id": response_id},
        {"type": "conversation.item.added", "item": {"id": item_id}},
        {"type": "response.output_item.added", "response_id": response_id},
        {"type": "response.content_part.added", "response_id": response_id},
        {"type": "response.speak", "response_id": response_id},
        {"type": "response.output_audio.delta", "response_id": response_id, "delta": "AAAA"},
        {"type": "response.output_audio.done", "response_id": response_id},
        {"type": "response.content_part.done", "response_id": response_id},
        {"type": "response.output_item.done", "response_id": response_id},
        {"type": "response.done", "response_id": response_id},
        {"type": "input_audio_buffer.committed"},
    ):
        state.add(event)

    assert not state.event_order_ok(require_input_commit=True)
    assert state.event_order_ok(
        require_input_commit=True,
        require_commit_before_response=False,
    )
    state.events.pop()
    assert not state.event_order_ok(
        require_input_commit=True,
        require_commit_before_response=False,
    )


def test_realtime_duplex_demo_accepts_overlap_unit_terminating_continuous_response():
    demo = _load_demo_module()
    state = demo.DemoState()
    state.add({"type": "response.created", "response_id": "resp-1"})
    state.add({"type": "response.done", "response_id": "resp-1"})

    assert demo._continuous_overlap_terminal_is_outcome(
        state,
        validation_mode="model-policy",
        model_unit_ready_while_active=True,
        before_created=1,
        before_model_listen=0,
    )
    assert not demo._continuous_overlap_terminal_is_outcome(
        state,
        validation_mode="response-required",
        model_unit_ready_while_active=True,
        before_created=1,
        before_model_listen=0,
    )


def test_realtime_duplex_demo_full_turn_duration_does_not_slice_audio():
    demo = _load_demo_module()
    pcm16 = b"\x01\x00" * (demo.PCM16_SAMPLE_RATE * 2)

    assert demo._select_turn_audio(pcm16, None) == pcm16
    assert len(demo._select_turn_audio(pcm16, 1000)) == demo.PCM16_SAMPLE_RATE * demo.PCM16_BYTES_PER_SAMPLE


def test_realtime_duplex_demo_distinct_inputs_compare_audio_content():
    demo = _load_demo_module()
    paths = [Path("first.wav"), Path("second.wav"), Path("third.wav")]

    assert demo._turn_inputs_are_distinct(paths, [b"first", b"second", b"third"]) is True
    assert demo._turn_inputs_are_distinct(paths, [b"same", b"same", b"third"]) is False
    assert demo._turn_inputs_are_distinct([paths[0], paths[0]], [b"first", b"second"]) is False


def _add_response_transcript(state, response_id, *, transcript, audio=True):
    state.add(
        {
            "type": "response.output_audio.delta",
            "response_id": response_id,
            "delta": "YQ==" if audio else "",
        }
    )
    if transcript:
        state.add(
            {
                "type": "response.output_audio_transcript.delta",
                "response_id": response_id,
                "delta": transcript,
            }
        )
        state.add(
            {
                "type": "response.output_audio_transcript.done",
                "response_id": response_id,
                "transcript": transcript,
            }
        )
    state.add(
        {
            "type": "response.done",
            "response_id": response_id,
            "response": {"id": response_id, "status": "completed"},
        }
    )


def test_realtime_duplex_demo_gate_checks_delta_done_and_turn_independence():
    demo = _load_demo_module()
    state = demo.DemoState()
    _add_response_transcript(
        state,
        "resp-1",
        transcript="第一轮回答",
    )
    _add_response_transcript(
        state,
        "resp-2",
        transcript="第二轮回答",
    )

    result = demo._evaluate_transcript_integrity(
        state,
        ["resp-1", "resp-2"],
        expected_empty_response_ids=set(),
        require_cross_turn_independence=True,
    )

    assert result["transcript_delta_done_ok"] is True
    assert result["cross_turn_independent_ok"] is True


def test_realtime_duplex_demo_speak_gate_accepts_one_decision_event_per_response():
    demo = _load_demo_module()
    state = demo.DemoState()
    state.add({"type": "response.created", "response": {"id": "resp-1"}})
    state.add(
        {
            "type": "response.speak",
            "response_id": "resp-1",
            "metadata": {"model_speak": True},
        }
    )

    assert demo._evaluate_response_speak_contract(state)["response_speak_contract_ok"] is True


def test_realtime_duplex_demo_speak_gate_rejects_duplicate_event():
    demo = _load_demo_module()
    state = demo.DemoState()
    state.add({"type": "response.created", "response": {"id": "resp-1"}})
    state.add({"type": "response.speak", "response_id": "resp-1"})
    state.add({"type": "response.speak", "response_id": "resp-1"})

    result = demo._evaluate_response_speak_contract(state)

    assert result["response_speak_contract_ok"] is False
    assert result["duplicate_response_speak_ids"] == ["resp-1"]


def test_realtime_duplex_demo_speak_gate_rejects_text_channel():
    demo = _load_demo_module()
    state = demo.DemoState()
    state.add({"type": "response.created", "response": {"id": "resp-1"}})
    state.add(
        {
            "type": "response.speak",
            "response_id": "resp-1",
            "text": "must be emitted through response.output_audio_transcript.delta",
        }
    )

    result = demo._evaluate_response_speak_contract(state)

    assert result["response_speak_contract_ok"] is False
    assert result["text_bearing_response_speak_count"] == 1


def test_realtime_duplex_demo_gate_rejects_cross_turn_tail_reuse():
    demo = _load_demo_module()
    state = demo.DemoState()
    _add_response_transcript(state, "resp-1", transcript="第一轮回答")
    _add_response_transcript(state, "resp-2", transcript="第二轮仍然带着第一轮回答")

    result = demo._evaluate_transcript_integrity(
        state,
        ["resp-1", "resp-2"],
        expected_empty_response_ids=set(),
        require_cross_turn_independence=True,
    )

    assert result["cross_turn_independent_ok"] is False


def test_realtime_duplex_demo_gate_rejects_terminal_only_previous_tail():
    demo = _load_demo_module()
    state = demo.DemoState()
    _add_response_transcript(state, "resp-1", transcript="上一轮回答结尾是的吗？")
    _add_response_transcript(state, "resp-2", transcript="的吗？")

    result = demo._evaluate_transcript_integrity(
        state,
        ["resp-1", "resp-2"],
        expected_empty_response_ids=set(),
        require_cross_turn_independence=True,
    )

    assert result["cross_turn_independent_ok"] is False


def test_realtime_duplex_demo_gate_rejects_delta_done_mismatch():
    demo = _load_demo_module()
    state = demo.DemoState()
    _add_response_transcript(state, "resp-1", transcript="delta文本")
    done = next(event for event in state.events if event.get("type") == "response.output_audio_transcript.done")
    done["transcript"] = "另一个done文本"

    result = demo._evaluate_transcript_integrity(
        state,
        ["resp-1"],
        expected_empty_response_ids=set(),
        require_cross_turn_independence=False,
    )

    assert result["transcript_delta_done_ok"] is False


def test_realtime_duplex_demo_gate_rejects_terminal_only_stale_tail():
    demo = _load_demo_module()
    state = demo.DemoState()
    _add_response_transcript(
        state,
        "resp-empty",
        transcript="的吗？",
        audio=False,
    )

    result = demo._evaluate_transcript_integrity(
        state,
        ["resp-empty"],
        expected_empty_response_ids={"resp-empty"},
        require_cross_turn_independence=False,
    )

    assert result["empty_turns_ok"] is False


def test_realtime_duplex_demo_gate_rejects_audio_without_transcript():
    demo = _load_demo_module()
    state = demo.DemoState()
    _add_response_transcript(
        state,
        "resp-audio-no-text",
        transcript="",
        audio=True,
    )

    result = demo._evaluate_transcript_integrity(
        state,
        ["resp-audio-no-text"],
        expected_empty_response_ids=set(),
        require_cross_turn_independence=False,
    )

    assert result["nonempty_audio_has_transcript_ok"] is False


def test_realtime_duplex_demo_response_required_rejects_unselected_audio_only_response():
    demo = _load_demo_module()
    state = demo.DemoState()
    _add_response_transcript(state, "resp-audio-only", transcript="", audio=True)
    _add_response_transcript(state, "resp-with-text", transcript="你好", audio=True)

    assert (
        demo._all_audio_responses_have_transcript(
            state,
            ["resp-audio-only", "resp-with-text"],
        )
        is False
    )


def test_realtime_duplex_demo_gate_rejects_incomplete_model_turn_sentence():
    demo = _load_demo_module()
    state = demo.DemoState()
    _add_response_transcript(state, "resp-1", transcript="哎，不是说好不")

    result = demo._evaluate_transcript_integrity(
        state,
        ["resp-1"],
        expected_empty_response_ids=set(),
        require_cross_turn_independence=False,
        require_terminal_punctuation=True,
    )

    assert result["terminal_punctuation_ok"] is False


def test_realtime_duplex_demo_gate_accepts_short_interjection_without_punctuation():
    demo = _load_demo_module()
    state = demo.DemoState()
    _add_response_transcript(state, "resp-1", transcript="哈哈")

    result = demo._evaluate_transcript_integrity(
        state,
        ["resp-1"],
        expected_empty_response_ids=set(),
        require_cross_turn_independence=False,
        require_terminal_punctuation=True,
    )

    assert result["terminal_punctuation_ok"] is True


def test_realtime_duplex_demo_response_required_skips_audio_only_model_turn(monkeypatch):
    demo = _load_demo_module()
    state = demo.DemoState()

    async def fake_send_pcm16(*args, **kwargs):
        state.add({"type": "response.created", "response": {"id": "resp-audio-only"}})
        _add_response_transcript(state, "resp-audio-only", transcript="", audio=True)
        state.add({"type": "response.created", "response": {"id": "resp-with-text"}})
        _add_response_transcript(state, "resp-with-text", transcript="你好", audio=True)

    class FakeWebSocket:
        async def send(self, payload):
            return None

    monkeypatch.setattr(demo, "_send_pcm16", fake_send_pcm16)

    response_id, outcome = asyncio.run(
        demo._send_clean_turn(
            FakeWebSocket(),
            state,
            b"\x00\x00",
            transcript="fixture",
            duration_ms=None,
            chunk_ms=200,
            timeout_s=0.1,
            require_audio=True,
            validation_mode="response-required",
        )
    )

    assert response_id == "resp-with-text"
    assert outcome == "speak"


@pytest.mark.parametrize("finished_before_commit", [False, True])
def test_realtime_duplex_demo_checkpoints_early_response_before_commit(monkeypatch, finished_before_commit):
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession
    from vllm_omni.engine.duplex.session.playback_ledger import apply_playback_ack

    demo = _load_demo_module()
    state = demo.DemoState()
    session = DuplexEngineSession(
        session_id="early-response",
        config=DuplexSessionConfig(model="test", playback_commit_policy="ack_only"),
        num_stages=1,
    )
    response_id = session.begin_response()

    def finish_response():
        session.end_response()
        state.add(
            {
                "type": "response.done",
                "response": {
                    "id": response_id,
                    "status": "completed",
                    "metadata": {"playback": {"sent_ms": 400}},
                },
            }
        )

    async def fake_send_pcm16(*args, **kwargs):
        session.append_assistant_text("hello")
        session.mark_audio_sent(400, text_chars=5, audio_complete=True)
        state.add({"type": "response.created", "response": {"id": response_id}})
        state.add({"type": "response.output_audio.delta", "response_id": response_id, "delta": "YQ=="})
        state.add({"type": "response.output_audio_transcript.delta", "response_id": response_id, "delta": "hello"})
        if finished_before_commit:
            finish_response()

    class FakeWebSocket:
        async def send(self, payload):
            event = demo.json.loads(payload)
            if event["type"] == "input_audio_buffer.commit":
                session.commit_audio_input(transcript="the complete input")
                if not finished_before_commit:
                    finish_response()
            elif event["type"] == "playback.ack":
                for reply in apply_playback_ack(session, event):
                    assert reply.type != "error", reply
                    state.add({"type": reply.type, "event": reply.details})

    monkeypatch.setattr(demo, "_send_pcm16", fake_send_pcm16)
    actual_id, outcome = asyncio.run(
        demo._send_clean_turn(
            FakeWebSocket(),
            state,
            b"\0\0",
            transcript="fixture",
            duration_ms=None,
            chunk_ms=200,
            timeout_s=0.1,
            require_audio=True,
            validation_mode="response-required",
        )
    )
    assert (actual_id, outcome) == (response_id, "speak")
    assert state.response_playback_history_committed(response_id)


def test_realtime_duplex_demo_no_hint_realtime_turn_omits_transcript_hint(monkeypatch):
    demo = _load_demo_module()
    state = demo.DemoState()
    captured = {}

    async def fake_send_pcm16(*args, **kwargs):
        del args
        captured.update(kwargs)
        state.add(
            {
                "type": "response.listen",
                "response": {"metadata": {"model_listen": True}},
            }
        )

    class FakeWebSocket:
        async def send(self, payload):
            del payload

    monkeypatch.setattr(demo, "_send_pcm16", fake_send_pcm16)

    response_id, outcome = asyncio.run(
        demo._send_clean_turn(
            FakeWebSocket(),
            state,
            b"\x00\x00",
            transcript="turn label only",
            duration_ms=None,
            chunk_ms=200,
            timeout_s=0.1,
            require_audio=False,
            validation_mode="model-policy",
            send_transcript_hint=False,
            realtime_input=True,
            model_policy_settle_s=0.01,
        )
    )

    assert response_id is None
    assert outcome == "listen"
    assert captured["hints"] == {}
    assert captured["realtime_delay"] is True


def test_realtime_duplex_demo_continuous_input_omits_browser_commit(monkeypatch):
    demo = _load_demo_module()
    state = demo.DemoState()

    async def fake_send_pcm16(*args, **kwargs):
        del args, kwargs
        state.add({"type": "response.created", "response": {"id": "resp-continuous"}})
        _add_response_transcript(state, "resp-continuous", transcript="连续输入", audio=True)

    class FakeWebSocket:
        def __init__(self):
            self.messages = []

        async def send(self, payload):
            self.messages.append(demo.json.loads(payload))

    monkeypatch.setattr(demo, "_send_pcm16", fake_send_pcm16)
    ws = FakeWebSocket()

    response_id, outcome = asyncio.run(
        demo._send_clean_turn(
            ws,
            state,
            b"\x00\x00",
            transcript="fixture",
            duration_ms=None,
            chunk_ms=200,
            timeout_s=0.1,
            require_audio=True,
            validation_mode="response-required",
            commit_input=False,
        )
    )

    assert response_id == "resp-continuous"
    assert outcome == "speak"
    assert not any(message.get("type") == "input_audio_buffer.commit" for message in ws.messages)


def test_realtime_duplex_demo_no_hint_gate_does_not_require_transcription_event():
    demo = _load_demo_module()

    assert demo._input_transcription_ok(0, transcript_hints_enabled=False)
    assert not demo._input_transcription_ok(0, transcript_hints_enabled=True)
    assert demo._input_transcription_ok(3, transcript_hints_enabled=True)


def test_realtime_duplex_demo_gate_rejects_server_errors():
    demo = _load_demo_module()
    state = demo.DemoState()
    state.add({"type": "error", "code": "runtime_signal_failed", "error": "signal failed"})

    errors = demo._unexpected_error_events(state)

    assert errors == [{"type": "error", "code": "runtime_signal_failed", "error": "signal failed"}]


def test_realtime_duplex_demo_model_policy_waits_for_speak_after_intermediate_listen(monkeypatch):
    demo = _load_demo_module()
    state = demo.DemoState()

    async def fake_send_pcm16(*args, **kwargs):
        del args, kwargs
        state.add(
            {
                "type": "response.listen",
                "response": {"metadata": {"model_listen": True}},
            }
        )

        async def delayed_speak():
            await asyncio.sleep(0.01)
            state.add({"type": "response.created", "response": {"id": "resp-delayed"}})
            _add_response_transcript(state, "resp-delayed", transcript="延迟回答", audio=False)

        asyncio.create_task(delayed_speak())

    class FakeWebSocket:
        async def send(self, payload):
            del payload

    monkeypatch.setattr(demo, "_send_pcm16", fake_send_pcm16)

    response_id, outcome = asyncio.run(
        demo._send_clean_turn(
            FakeWebSocket(),
            state,
            b"\x00\x00",
            transcript="fixture",
            duration_ms=None,
            chunk_ms=200,
            timeout_s=0.2,
            require_audio=False,
            validation_mode="model-policy",
            model_policy_settle_s=0.05,
        )
    )

    assert response_id == "resp-delayed"
    assert outcome == "speak"


def test_realtime_duplex_demo_playback_gate_covers_unassigned_completed_response():
    demo = _load_demo_module()
    state = demo.DemoState()
    for response_id in ("resp-assigned", "resp-unassigned"):
        state.add({"type": "response.created", "response": {"id": response_id}})
        state.add(
            {
                "type": "response.done",
                "response": {
                    "id": response_id,
                    "metadata": {"playback": {"sent_ms": 1200}},
                },
            }
        )
    state.add(
        {
            "type": "playback.acknowledged",
            "event": {
                "item_id": "item_resp-assigned",
                "history_committed": True,
            },
        }
    )

    assert not demo._all_response_playback_settled(
        state,
        state.completed_response_ids(),
    )


def test_realtime_duplex_demo_acks_unassigned_completed_response():
    demo = _load_demo_module()
    state = demo.DemoState()
    for response_id in ("resp-assigned", "resp-unassigned"):
        state.add({"type": "response.created", "response": {"id": response_id}})
        state.add(
            {
                "type": "response.done",
                "response": {
                    "id": response_id,
                    "metadata": {"playback": {"sent_ms": 1200}},
                },
            }
        )
    state.add(
        {
            "type": "playback.acknowledged",
            "event": {
                "item_id": "item_resp-assigned",
                "history_committed": True,
            },
        }
    )

    class FakeWebSocket:
        def __init__(self):
            self.messages = []

        async def send(self, payload):
            message = demo.json.loads(payload)
            self.messages.append(message)
            state.add(
                {
                    "type": "playback.acknowledged",
                    "event": {
                        "item_id": message["item_id"],
                        "history_committed": True,
                    },
                }
            )

    ws = FakeWebSocket()
    asyncio.run(demo._ack_all_completed_response_playback(ws, state, timeout_s=0.1))

    assert [message["response_id"] for message in ws.messages] == ["resp-unassigned"]
    assert demo._all_response_playback_settled(state, state.completed_response_ids())


@pytest.mark.parametrize(
    "transcript,acked_ms,ack_item,accepted",
    [
        ("", 1200, "item_resp-audio", True),
        ("", 600, "item_resp-audio", False),
        ("", 1200, "item_other", False),
        ("hello", 1200, "item_resp-audio", False),
    ],
)
def test_realtime_duplex_demo_audio_only_playback_ack(transcript, acked_ms, ack_item, accepted):
    demo = _load_demo_module()
    state = demo.DemoState()
    state.add({"type": "response.created", "response": {"id": "resp-audio"}})
    _add_response_transcript(state, "resp-audio", transcript=transcript)
    state.events[-1]["response"]["metadata"] = {"playback": {"sent_ms": 1200}}

    class FakeWebSocket:
        async def send(self, payload):
            state.add(
                {
                    "type": "playback.acknowledged",
                    "event": {
                        "item_id": ack_item,
                        "history_committed": False,
                        "playback": {"committed_ms": acked_ms},
                    },
                }
            )

    async def acknowledge():
        await demo._ack_response_playback(
            FakeWebSocket(), state, "resp-audio", timeout_s=0.05, label="audio-only response"
        )

    if accepted:
        asyncio.run(acknowledge())
        assert demo._all_response_playback_settled(state, ["resp-audio"])
        assert not state.response_playback_history_committed("resp-audio")
    else:
        with pytest.raises(TimeoutError):
            asyncio.run(acknowledge())


def test_realtime_duplex_demo_playback_surfaces_server_error():
    demo = _load_demo_module()
    state = demo.DemoState()
    state.add(
        {
            "type": "response.done",
            "response": {
                "id": "resp-late",
                "metadata": {"playback": {"sent_ms": 400}},
            },
        }
    )

    class FakeWebSocket:
        async def send(self, payload):
            state.add({"type": "error", "code": "playback_ack_too_late", "message": "late ACK"})

    with pytest.raises(RuntimeError, match="resp-late.*playback_ack_too_late"):
        asyncio.run(
            demo._ack_response_playback(FakeWebSocket(), state, "resp-late", timeout_s=0.1, label="second turn")
        )


def test_realtime_duplex_demo_model_policy_does_not_assume_one_response_per_physical_input():
    demo = _load_demo_module()

    assert demo._response_cardinality_ok(
        ["resp-1", "resp-2", "resp-3", "resp-4"],
        expected_turns=3,
        validation_mode="model-policy",
    )
    assert not demo._response_cardinality_ok(
        ["resp-1", "resp-2", "resp-3", "resp-4"],
        expected_turns=3,
        validation_mode="response-required",
    )
    assert demo._response_cardinality_ok(
        ["resp-1", "resp-2", "resp-3", "resp-4"],
        expected_turns=3,
        validation_mode="response-required",
        allow_extra_responses=True,
    )
    assert not demo._response_cardinality_ok(
        ["resp-1", "resp-2"],
        expected_turns=3,
        validation_mode="response-required",
        allow_extra_responses=True,
    )


def test_realtime_duplex_demo_only_requires_cross_turn_independence_for_response_required():
    demo = _load_demo_module()

    assert not demo._requires_cross_turn_independence(
        validation_mode="model-policy",
        distinct_inputs_required=True,
    )
    assert demo._requires_cross_turn_independence(
        validation_mode="response-required",
        distinct_inputs_required=True,
    )
    assert not demo._requires_cross_turn_independence(
        validation_mode="response-required",
        distinct_inputs_required=False,
    )


def test_realtime_duplex_demo_drains_late_model_response_before_close():
    demo = _load_demo_module()
    state = demo.DemoState()
    state.add({"type": "response.created", "response": {"id": "resp-first"}})
    state.add({"type": "response.done", "response": {"id": "resp-first"}})

    class FakeWebSocket:
        def __init__(self):
            self.messages = []

        async def send(self, payload):
            self.messages.append(demo.json.loads(payload))

    async def run_fixture():
        async def finish_late_response():
            await asyncio.sleep(0.01)
            state.add({"type": "response.created", "response": {"id": "resp-late"}})
            await asyncio.sleep(0.01)
            state.add({"type": "response.done", "response": {"id": "resp-late"}})

        late_response = asyncio.create_task(finish_late_response())
        ws = FakeWebSocket()
        await demo._drain_model_policy_responses(
            ws,
            state,
            timeout_s=0.2,
            settle_s=0.03,
        )
        await late_response
        return ws

    ws = asyncio.run(run_fixture())

    assert state.completed_response_ids() == ["resp-first", "resp-late"]
    assert not [message for message in ws.messages if message.get("type") == "session.close"]


def test_realtime_duplex_demo_model_response_drain_times_out_with_active_ids():
    demo = _load_demo_module()
    state = demo.DemoState()
    state.add({"type": "response.created", "response": {"id": "resp-active"}})

    class FakeWebSocket:
        async def send(self, payload):
            del payload

    with pytest.raises(TimeoutError, match="resp-active"):
        asyncio.run(
            demo._drain_model_policy_responses(
                FakeWebSocket(),
                state,
                timeout_s=0.03,
                settle_s=0.01,
            )
        )


def test_realtime_duplex_demo_waits_at_each_model_unit_and_stops_after_speak():
    demo = _load_demo_module()

    class FakeWebSocket:
        def __init__(self):
            self.messages = []

        async def send(self, payload):
            self.messages.append(demo.json.loads(payload))

    async def run_fixture():
        ws = FakeWebSocket()
        model_unit_message_counts = []

        async def on_model_unit_ready():
            model_unit_message_counts.append(len(ws.messages))
            await asyncio.sleep(0)
            return len(model_unit_message_counts) < 2

        await demo._send_pcm16(
            ws,
            b"\x01\x00" * (demo.PCM16_SAMPLE_RATE * 3),
            chunk_ms=200,
            realtime_delay=False,
            on_model_unit_ready=on_model_unit_ready,
        )
        return ws, model_unit_message_counts

    ws, model_unit_message_counts = asyncio.run(run_fixture())

    assert model_unit_message_counts == [5, 10]
    assert len(ws.messages) == 10


def _sent_video_frames(messages: list[dict[str, object]]) -> list[list[str]]:
    frames: list[list[str]] = []
    for message in messages:
        raw = message.get("video_frames")
        if not isinstance(raw, list):
            continue
        frames.append([frame for frame in raw if isinstance(frame, str)])
    return frames


def _decode_jpeg_size(frame_b64: str) -> tuple[int, int]:
    import io

    from PIL import Image

    return Image.open(io.BytesIO(base64.b64decode(frame_b64))).size


class _RecordingWebSocket:
    def __init__(self, demo):
        self._demo = demo
        self.messages: list[dict[str, object]] = []

    async def send(self, payload):
        self.messages.append(self._demo.json.loads(payload))


def _send_seconds_of_audio(demo, *, seconds: int, frames: list[str], stacked: list[str | None] | None = None):
    ws = _RecordingWebSocket(demo)
    asyncio.run(
        demo._send_pcm16(
            ws,
            b"\x01\x00" * (demo.PCM16_SAMPLE_RATE * seconds),
            chunk_ms=200,
            realtime_delay=False,
            frames_b64=frames,
            stacked_frames_b64=stacked,
        )
    )
    return ws.messages


def test_realtime_duplex_demo_streams_one_video_frame_per_model_unit():
    demo = _load_demo_module()

    messages = _send_seconds_of_audio(demo, seconds=3, frames=["f0", "f1", "f2", "f3"])

    # Frame k rides the append that closes model unit k, so Stage0 can bind it
    # to that unit's audio. 3 s of audio closes units at 1000, 2000, and 3000 ms.
    assert _sent_video_frames(messages) == [["f0"], ["f1"], ["f2"]]
    frame_indices = [index for index, message in enumerate(messages) if "video_frames" in message]
    assert frame_indices == [4, 9, 14]
    # The carrying appends are exactly the ones that reach a unit boundary.
    assert [messages[index]["audio_end_ms"] for index in frame_indices] == [1000, 2000, 3000]


def test_realtime_duplex_demo_never_sends_a_frame_before_its_unit_can_close():
    """Regression: frame 0 used to ride the very first 200 ms append.

    Stage0 cannot close a unit until 1000 ms of audio has arrived, and it does
    not carry frames across appends, so a frame sent that early was silently
    dropped and every later frame ended up one unit ahead of its audio.
    """
    demo = _load_demo_module()

    messages = _send_seconds_of_audio(demo, seconds=3, frames=["f0", "f1", "f2"])

    carried = [message for message in messages if "video_frames" in message]
    assert carried, "expected at least one frame to be sent"
    for message in carried:
        assert message["audio_end_ms"] >= demo.duplex_unit_boundary_ms(0)


def test_realtime_duplex_demo_holds_the_last_video_frame_when_audio_outlives_the_clip():
    demo = _load_demo_module()

    # 4 s of audio closes four units; the two-frame clip holds its last frame.
    assert _sent_video_frames(_send_seconds_of_audio(demo, seconds=4, frames=["a", "b"])) == [
        ["a"],
        ["b"],
        ["b"],
        ["b"],
    ]
    # A still image is a one-element clip and therefore repeats every unit.
    assert _sent_video_frames(_send_seconds_of_audio(demo, seconds=3, frames=["still"])) == [
        ["still"],
        ["still"],
        ["still"],
    ]


def test_realtime_duplex_demo_sends_each_units_stacked_composite_next_to_its_base_frame():
    demo = _load_demo_module()

    messages = _send_seconds_of_audio(
        demo,
        seconds=4,
        frames=["f0", "f1", "f2"],
        stacked=["s0", "s1", None],
    )

    # Official pairing is frame_list=[base, composite of that unit's interior],
    # so the composite belongs to the same unit as the base beside it -- never
    # to the previous one. A unit without interior sub-frames sends base alone.
    assert _sent_video_frames(messages) == [["f0", "s0"], ["f1", "s1"], ["f2"], ["f2"]]


def test_minicpmo_duplex_camera_fixture_returns_flat_base_frame_track(tmp_path, monkeypatch):
    from tests.e2e.online_serving.helpers import minicpmo_4_5_duplex as fixtures
    from tests.e2e.online_serving.helpers import minicpmo_realtime_duplex_scenarios as demo
    from tests.helpers import media

    video_path = tmp_path / "camera.mp4"
    monkeypatch.setattr(
        media,
        "generate_synthetic_video",
        lambda *args, **kwargs: {"file_path": str(video_path)},
    )
    monkeypatch.setattr(
        demo,
        "_video_frames_from_file",
        lambda path: (["frame-0", "frame-1"], [None, None]),
    )

    frames = fixtures.duplex_camera_frames(seconds=2, cache_dir=tmp_path)

    assert frames == ["frame-0", "frame-1"]


def test_realtime_duplex_demo_decodes_a_video_file_into_one_frame_per_second(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("imageio")
    from tests.helpers.media import generate_synthetic_video

    demo = _load_demo_module()
    # 30 fps synthetic clip: 90 frames is 3 s of camera input.
    video = generate_synthetic_video(64, 64, 90, cache_dir=tmp_path)

    frames, stacked = demo._resolve_video_frames(SimpleNamespace(input_video=video["file_path"]))

    assert len(frames) == 3
    assert all(base64.b64decode(frame, validate=True)[:3] == b"\xff\xd8\xff" for frame in frames)
    assert len(set(frames)) == 3
    # stack_frames defaults to 1, so there is nothing to stack.
    assert stacked == [None, None, None]


def test_realtime_duplex_demo_stacks_a_units_interior_subframes_into_one_composite(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("imageio")
    from tests.helpers.media import generate_synthetic_video

    demo = _load_demo_module()
    video = generate_synthetic_video(64, 64, 90, cache_dir=tmp_path)

    frames, stacked = demo._resolve_video_frames(SimpleNamespace(input_video=video["file_path"], stack_frames=5))

    # stack_frames=5 raises the visual refresh rate to 5 fps, but the four
    # interior sub-frames of each second collapse into a single composite, so
    # the wire still carries 2 images per unit and the audio cadence is
    # untouched.
    assert len(frames) == 3
    assert len(stacked) == 3
    assert all(frame is not None for frame in stacked)
    assert all(base64.b64decode(frame, validate=True)[:3] == b"\xff\xd8\xff" for frame in stacked)
    composite = _decode_jpeg_size(stacked[0])
    assert composite != _decode_jpeg_size(frames[0])


def test_example_demo_uses_external_wav_duration_and_skips_video_soundtrack(tmp_path, monkeypatch):
    demo = _load_example_demo_module()
    wav = tmp_path / "external.wav"
    demo.write_pcm16_wav(wav, b"\x00\x00" * (demo.PCM16_SAMPLE_RATE * 2), sample_rate_hz=demo.PCM16_SAMPLE_RATE)
    soundtrack_calls: list[object] = []

    def fake_soundtrack(*args, **kwargs):
        soundtrack_calls.append(1)
        raise AssertionError("video soundtrack must not be loaded when --input-wav is set")

    def fake_frames(video_path, work_dir, *, fps, max_side, duration_s, stack_frames):
        assert video_path == Path("/tmp/silent.mp4")
        assert fps == 1.0
        assert duration_s == pytest.approx(2.0)
        return ["f0", "f1"], [None, None]

    monkeypatch.setattr(demo, "_extract_video_soundtrack", fake_soundtrack)
    monkeypatch.setattr(demo, "_extract_video_frames", fake_frames)

    wav_out, frames, stacked = demo._resolve_duplex_av_inputs(
        input_wav=str(wav),
        input_video="/tmp/silent.mp4",
        work_dir=tmp_path / "video_input",
        fps=1.0,
        max_side=0,
    )

    assert wav_out == str(wav)
    assert frames == ["f0", "f1"]
    assert stacked == [None, None]
    assert soundtrack_calls == []


def test_example_demo_extracts_video_soundtrack_only_when_wav_is_absent(tmp_path, monkeypatch):
    demo = _load_example_demo_module()
    extracted = tmp_path / "from_video.wav"
    demo.write_pcm16_wav(extracted, b"\x00\x00" * demo.PCM16_SAMPLE_RATE, sample_rate_hz=demo.PCM16_SAMPLE_RATE)

    def fake_extract(video_path, work_dir, *, fps, max_side, stack_frames):
        assert video_path == Path("/tmp/clip.mp4")
        return extracted, ["v0"], ["s0"]

    monkeypatch.setattr(demo, "_video_has_audio", lambda path: True)
    monkeypatch.setattr(demo, "_extract_video_input", fake_extract)

    wav_out, frames, stacked = demo._resolve_duplex_av_inputs(
        input_wav=None,
        input_video="/tmp/clip.mp4",
        work_dir=tmp_path / "video_input",
        fps=1.0,
        max_side=0,
    )

    assert wav_out == str(extracted)
    assert frames == ["v0"]
    assert stacked == ["s0"]


def test_realtime_duplex_demo_prefers_a_video_over_a_still_frame_image(tmp_path):
    demo = _load_demo_module()
    still = tmp_path / "frame.jpg"
    still.write_bytes(b"\xff\xd8\xff-still")

    # A still has no interior sub-frames, so it never stacks.
    assert demo._resolve_video_frames(SimpleNamespace(frame_image=str(still))) == (
        [base64.b64encode(still.read_bytes()).decode("ascii")],
        [None],
    )
    assert demo._resolve_video_frames(
        SimpleNamespace(frame_image=str(still), video_frames_b64=["preset"]),
    ) == (["preset"], [None])
    assert demo._resolve_video_frames(SimpleNamespace()) == ([], [])


def test_realtime_duplex_demo_listen_only_overlap_accepts_silence_unit_before_first_done(monkeypatch):
    demo = _load_demo_module()
    state = demo.DemoState()
    send_calls = 0

    async def fake_send_pcm16(*args, **kwargs):
        nonlocal send_calls
        send_calls += 1
        if send_calls == 1:
            assert len(args[1]) == 2 + demo.PCM16_SAMPLE_RATE * demo.PCM16_BYTES_PER_SAMPLE
            state.add({"type": "input_audio_buffer.speech_started", "turn": 1})
            state.add({"type": "response.created", "response": {"id": "resp-first"}})
            state.add(
                {
                    "type": "response.output_audio.delta",
                    "response_id": "resp-first",
                    "delta": "YQ==",
                }
            )
            assert await kwargs["on_model_unit_ready"]() is False
            return

        del args
        assert not state.response_done("resp-first")
        kwargs["on_model_unit_ready"]()
        _add_response_transcript(state, "resp-first", transcript="第一轮完成", audio=False)
        state.add({"type": "response.created", "response": {"id": "resp-second"}})
        _add_response_transcript(state, "resp-second", transcript="第二轮完成", audio=True)

    class FakeWebSocket:
        def __init__(self):
            self.messages = []

        async def send(self, payload):
            self.messages.append(payload)

    monkeypatch.setattr(demo, "_send_pcm16", fake_send_pcm16)
    ws = FakeWebSocket()

    response_ids, outcomes, overlap_ok = asyncio.run(
        demo._send_listen_only_overlap_pair(
            ws,
            state,
            b"\x00\x00",
            b"\x00\x00",
            transcripts=("first", "second"),
            durations_ms=(None, None),
            chunk_ms=200,
            timeout_s=0.2,
            send_transcript_hint=False,
            realtime_input=True,
            model_policy_settle_s=0.01,
            validation_mode="response-required",
            silence_ms=1000,
        )
    )

    assert response_ids == ["resp-first", "resp-second"]
    assert outcomes == ["speak", "speak"]
    assert overlap_ok is True
    assert sum(demo.json.loads(message)["type"] == "input_audio_buffer.commit" for message in ws.messages) == 2


def test_realtime_duplex_demo_playback_ack_identifies_and_commits_response():
    demo = _load_demo_module()
    state = demo.DemoState()
    response_id = "resp-overlap-second"
    state.add(
        {
            "type": "response.done",
            "response": {
                "id": response_id,
                "metadata": {"playback": {"sent_ms": 1200}},
            },
        }
    )

    class FakeWebSocket:
        def __init__(self):
            self.messages = []

        async def send(self, payload):
            message = demo.json.loads(payload)
            self.messages.append(message)
            state.add(
                {
                    "type": "playback.acknowledged",
                    "event": {
                        "item_id": message.get("item_id"),
                        "history_committed": message.get("item_id") == f"item_{response_id}",
                    },
                }
            )

    ws = FakeWebSocket()
    asyncio.run(
        demo._ack_response_playback(
            ws,
            state,
            response_id,
            timeout_s=0.1,
            label="overlap second",
        )
    )

    assert ws.messages == [
        {
            "type": "playback.ack",
            "response_id": response_id,
            "item_id": f"item_{response_id}",
            "played_ms": 1200,
            "committed_ms": 1200,
        }
    ]
    assert state.playback_history_committed_count == 1


def test_realtime_duplex_demo_writes_audio_per_response(tmp_path):
    demo = _load_demo_module()
    state = demo.DemoState()
    for response_id, payload in (("resp-1", b"\x01\x00"), ("resp-2", b"\x02\x00")):
        state.add({"type": "response.created", "response": {"id": response_id}})
        state.add(
            {
                "type": "response.output_audio.delta",
                "response_id": response_id,
                "delta": demo.base64.b64encode(payload).decode(),
                "sample_rate_hz": 24000,
            }
        )

    demo._write_demo_artifacts(state, tmp_path, output_audio_format="pcm16")

    for index, expected in enumerate((b"\x01\x00", b"\x02\x00"), start=1):
        with wave.open(str(tmp_path / f"response_{index:02d}.wav"), "rb") as wf:
            assert wf.getframerate() == 24000
            assert wf.readframes(wf.getnframes()) == expected


def test_realtime_duplex_demo_replay_tail_window_bounds(monkeypatch):
    """A tiny positive duration must skip the replay instead of slicing [-0:]."""
    demo = _load_example_demo_module()
    window = demo._replay_tail_window
    # 180 s of audio plus 1 fps video, 15 s tail: exactly one scene window.
    assert window(2_880_000, 180, 15.0, 16_000, 1) == (240_000, 15)
    # The video window scales with the caller's frame rate, not 1 s == 1 frame.
    assert window(2_880_000, 360, 15.0, 16_000, 2) == (240_000, 30)
    # A window longer than the input clamps to the full input.
    assert window(128_000, 10, 15.0, 16_000, 1) == (128_000, 10)
    # 0.3 s at 1 fps rounds to zero frames while audio rounds to 4800
    # samples: video_frames[-0:] would keep every frame, so the replay is
    # skipped rather than pairing a short audio tail with the entire video.
    assert window(2_880_000, 180, 0.3, 16_000, 1) is None
    # Without video, the audio tail alone is still a valid window.
    assert window(2_880_000, 0, 0.3, 16_000, 1) == (4_800, 0)
    # Durations shorter than one audio sample are skipped as well.
    assert window(2_880_000, 0, 1e-5, 16_000, 1) is None
    # Start both tracks at frame 14 (14 s), rather than pairing 14.8 s audio with frame 16.
    assert window(291_200, 19, 3.4, 16_000, 1) == (67_200, 5)
    assert window(291_200, 37, 3.4, 16_000, 2) == (59_200, 8)
    assert window(291_200, 0, 3.4, 16_000, 1) == (54_400, 0)
    assert window(291_200, 19, 1e308, 16_000, 1) == (291_200, 19)
    for value in (float("inf"), float("-inf"), float("nan")):
        assert window(291_200, 19, value, 16_000, 1) is None
        monkeypatch.setattr(sys, "argv", ["demo", "--input-wav", "input.wav", f"--post-commit-replay-seconds={value}"])
        with pytest.raises(SystemExit) as exc:
            demo.parse_args()
        assert exc.value.code == 2


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        ("cancelled", True),
        ("completed_cleared", True),
        ("completed_after_onset", False),
        ("completed_after_onset_with_audio", False),
        ("completed_uncleared", False),
        ("wrong_clear_target", False),
        ("wrong_cancel_reason", False),
        ("stale_audio", False),
        ("duplicate_terminal", False),
        ("missing_followup_audio", False),
    ],
)
def test_server_vad_interrupt_validates_generation_and_playback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scenario: str, expected: bool
) -> None:
    from tests.e2e.online_serving import run_minicpmo_realtime_duplex_server_vad as driver

    def terminal(response_id, status, reason):
        return {
            "type": "response.done",
            "response": {"id": response_id, "status": status, "status_details": {"reason": reason}},
        }

    def audio(response_id):
        return {"type": "response.output_audio.delta", "response_id": response_id}

    completed = scenario in {
        "completed_cleared",
        "completed_after_onset",
        "completed_after_onset_with_audio",
        "completed_uncleared",
        "wrong_clear_target",
        "stale_audio",
    }
    target_done = terminal(
        "target", "completed" if completed else "cancelled", "stop" if completed else "turn_detected"
    )
    if scenario == "wrong_cancel_reason":
        target_done["response"]["status_details"]["reason"] = "client_cancelled"
    onset = {"type": "input_audio_buffer.speech_started"}
    tail = [target_done, onset] if completed else [onset, target_done]
    if scenario in {"completed_after_onset", "completed_after_onset_with_audio"}:
        tail = [onset]
        if scenario == "completed_after_onset_with_audio":
            tail.append(audio("target"))
        tail.append(target_done)
    if completed and scenario != "completed_uncleared":
        tail.append(
            {
                "type": "output_audio_buffer.cleared",
                "response_id": "other" if scenario == "wrong_clear_target" else "target",
            }
        )
    if scenario == "stale_audio":
        tail.append(audio("target"))
    if scenario == "duplicate_terminal":
        tail.append(target_done)
    tail.extend([{"type": "input_audio_buffer.speech_stopped"}, {"type": "input_audio_buffer.committed"}])
    if scenario != "missing_followup_audio":
        tail.append(audio("followup"))
    tail.append(terminal("followup", "completed", "stop"))

    class Client:
        def __init__(self, url):
            self.events = driver.RealtimeEventCollector()
            self.streams = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def configure(self, *args, **kwargs):
            pass

        async def stream_pcm16(self, *args, **kwargs):
            events = (
                [{"type": "response.created", "response": {"id": "target"}}, audio("target")]
                if self.streams == 0
                else tail
            )
            self.streams += 1
            for event in events:
                self.events.add(event, received_at_s=float(len(self.events.events)))

        async def commit(self):
            pass

        async def close_session(self, **kwargs):
            pass

    async def wait_for(predicate, **kwargs):
        assert predicate()

    ref_audio = tmp_path / "reference.wav"
    ref_audio.write_bytes(b"reference")
    monkeypatch.setattr(driver, "RealtimeDuplexClient", Client)
    monkeypatch.setattr(driver, "read_pcm16_wav", lambda path: b"\0\0")
    monkeypatch.setattr(driver, "wait_for_condition", wait_for)
    result = asyncio.run(
        driver.run_server_vad_interrupt(
            SimpleNamespace(
                url="ws://localhost/v1/realtime",
                model="test",
                input_wav="initial.wav",
                interrupt_wav="interrupt.wav",
                ref_audio=str(ref_audio),
                chunk_ms=200,
                timeout_s=1,
            )
        )
    )
    assert result["ok"] is expected


def test_minicpmo_5_5_resume_keeps_explicit_model():
    demo = _load_demo_module()
    multi = _load_multi_demo_module()
    model = "openbmb/MiniCPM-o-5_5"
    url = demo._url_with_model("ws://localhost:8099/v1/realtime?custom=1", model)
    query = parse_qs(urlsplit(multi._with_resume_mode(url)).query)
    assert query == {"duplex": ["1"], "model": [model], "resume": ["1"], "custom": ["1"]}


def test_minicpmo_5_5_duplex_speech_preserves_session_overrides():
    from vllm_omni.engine.duplex.config import DuplexSessionConfig

    demo = _load_demo_module()

    event = demo._session_update_event(
        SimpleNamespace(
            model="openbmb/MiniCPM-o-5_5",
            output_audio_format="pcm16",
            short_ack_ms=1200,
            session_id=None,
            validation_mode="response-required",
            temperature=None,
            session_extra_body={"force_listen_count": 5, "ls_speak_threshold": 0.0},
        )
    )

    config = DuplexSessionConfig.from_realtime(event["session"])
    assert config.model == "openbmb/MiniCPM-o-5_5"
    assert config.temperature == 0.0
    assert config.extra_body["auto_response"] is True
    assert config.extra_body["force_listen_count"] == 5
    assert config.extra_body["ls_speak_threshold"] == 0.0


def test_realtime_duplex_demo_force_listen_ms_tags_prefix_chunks_per_turn():
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.input import MiniCPMO45PcmAppendBuffer
    from vllm_omni.protocol.realtime.audio_input import decode_audio_append
    from vllm_omni.protocol.realtime.session import RealtimeInputDefaults

    demo = _load_demo_module()
    pcm16 = b"\x01\x10" * (demo.PCM16_SAMPLE_RATE * 54 // 10)
    frames = [base64.b64encode(b"\xff\xd8\xff\xd9" + bytes([i])).decode("ascii") for i in range(5)]

    ws = _RecordingWebSocket(demo)
    asyncio.run(
        demo._send_pcm16(
            ws,
            pcm16,
            chunk_ms=200,
            realtime_delay=False,
            frames_b64=frames,
            force_listen_ms=5000,
        )
    )

    assert [msg["audio_end_ms"] for msg in ws.messages] == [200 * (i + 1) for i in range(27)]
    assert all(msg.get("force_listen") is True for msg in ws.messages[:25])
    assert all("force_listen" not in msg for msg in ws.messages[25:])

    audio_buffer = MiniCPMO45PcmAppendBuffer()
    defaults = RealtimeInputDefaults()
    op = 0
    for _turn in range(2):
        emitted: list[tuple[bool, list[str]]] = []
        for msg in ws.messages:
            decoded = decode_audio_append(msg, defaults=defaults)
            op += 1
            payload: dict[str, object] = {
                "type": "audio",
                "audio": base64.b64encode(decoded.audio).decode("ascii"),
                "format": decoded.format,
                "sample_rate_hz": decoded.sample_rate_hz,
                "force_listen": bool(decoded.hints.get("force_listen", False)),
                "is_speech": bool(decoded.is_speech),
            }
            if decoded.video_frames:
                payload["video_frames"] = list(decoded.video_frames)
            reservation = audio_buffer.prepare_append(
                payload,
                operation_id=f"op-{op}",
                chunk_period_ms=1000,
            )
            if reservation is not None:
                reservation.commit()
                assert reservation.payload is not None
                emitted.append(
                    (
                        bool(reservation.payload["force_listen"]),
                        list(reservation.payload.get("video_frames") or []),
                    )
                )
        op += 1
        committed = audio_buffer.prepare_commit(operation_id=f"op-{op}", chunk_period_ms=1000)
        committed.commit()
        assert committed.payload is not None
        emitted.append(
            (
                bool(committed.payload["force_listen"]),
                list(committed.payload.get("video_frames") or []),
            )
        )
        assert emitted == [(True, [frame]) for frame in frames] + [(False, [])]


def test_realtime_duplex_demo_send_clean_turn_forwards_force_listen_ms(monkeypatch):
    demo = _load_demo_module()
    state = demo.DemoState()
    forwarded: list[int] = []

    async def fake_send_pcm16(*args, force_listen_ms: int = 0, **kwargs):
        del args, kwargs
        forwarded.append(force_listen_ms)
        state.add({"type": "response.created", "response": {"id": "resp-1"}})
        _add_response_transcript(state, "resp-1", transcript="ok", audio=True)

    class FakeWebSocket:
        async def send(self, payload):
            del payload

    monkeypatch.setattr(demo, "_send_pcm16", fake_send_pcm16)

    response_id, outcome = asyncio.run(
        demo._send_clean_turn(
            FakeWebSocket(),
            state,
            b"\x01\x10" * 1600,
            transcript="turn",
            duration_ms=None,
            chunk_ms=200,
            timeout_s=0.1,
            require_audio=True,
            validation_mode="response-required",
            force_listen_ms=5000,
        )
    )

    assert (response_id, outcome) == ("resp-1", "speak")
    assert forwarded == [5000]


def test_realtime_duplex_demo_run_demo_forwards_turn_force_listen_ms(tmp_path, monkeypatch):
    demo = _load_demo_module()
    forwarded: list[int] = []

    class FakeWebSocket:
        def __init__(self):
            self.inbox: asyncio.Queue[str] = asyncio.Queue()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def send(self, payload):
            event = demo.json.loads(payload)
            if event.get("type") == "session.update":
                await self.inbox.put(demo.json.dumps({"type": "session.created", "session": {"id": "sess-1"}}))
            elif event.get("type") == "session.close":
                await self.inbox.put(demo.json.dumps({"type": "session.closed"}))

        async def recv(self):
            return await self.inbox.get()

    async def fake_send_clean_turn(ws, state, pcm16, *, force_listen_ms: int = 0, **kwargs):
        del ws, pcm16, kwargs
        forwarded.append(force_listen_ms)
        response_id = f"resp-{len(forwarded)}"
        state.add({"type": "response.created", "response": {"id": response_id}})
        _add_response_transcript(state, response_id, transcript=f"reply {len(forwarded)}", audio=True)
        return response_id, "speak"

    monkeypatch.setattr(demo.websockets, "connect", lambda *args, **kwargs: FakeWebSocket())
    monkeypatch.setattr(demo, "_read_wav_pcm16", lambda path: b"\x01\x10" * 1600)
    monkeypatch.setattr(demo, "_send_clean_turn", fake_send_clean_turn)

    args = SimpleNamespace(
        url="ws://127.0.0.1:8099/v1/realtime?duplex=1",
        model="openbmb/MiniCPM-o-5_5",
        input_wav=str(tmp_path / "in.wav"),
        output_dir=str(tmp_path / "out"),
        output_audio_format="pcm16",
        chunk_ms=200,
        first_turn_ms=1400,
        turn_duration_ms=[0, 0],
        first_turn_transcript="turn",
        omit_transcript_hints=True,
        realtime_input=False,
        validation_mode="response-required",
        temperature=0.0,
        scenario="sequential",
        require_audio=True,
        short_ack_ms=350,
        turns=2,
        timeout_s=5.0,
        model_policy_settle_ms=10,
        session_extra_body={"ls_speak_threshold": 0.0},
        turn_force_listen_ms=5000,
    )
    result = asyncio.run(demo.run_demo(args))

    assert forwarded == [5000, 5000]
    assert result["done_count"] == 2


@pytest.mark.parametrize(
    ("modalities", "reply_event", "should_pass"),
    [
        (("text",), {"type": "response.output_text.delta", "response_id": "r2", "delta": "hello"}, True),
        (("text",), {"type": "response.output_text.delta", "response_id": "r2", "delta": "   "}, False),
        (
            ("text", "audio"),
            {"type": "response.output_audio.delta", "response_id": "r2", "delta": "AQIDBA=="},
            True,
        ),
    ],
)
def test_cancel_probe_validates_text_and_audio_modalities(monkeypatch, modalities, reply_event, should_pass):
    from tests.e2e.online_serving import run_minicpmo_5_5_cancel as cancel_probe

    scripted = [
        {"type": "session.updated", "session": {"output_sample_rate_hz": 24000}},
        {"type": "response.created", "response": {"id": "r1", "status": "in_progress"}},
        {"type": "response.done", "response": {"id": "r1", "status": "cancelled"}},
        {"type": "response.created", "response": {"id": "r2", "status": "in_progress"}},
        reply_event,
        {"type": "response.done", "response": {"id": "r2", "status": "completed"}},
    ]
    recorded: dict[str, object] = {}

    class _FakeClient:
        def __init__(self, url, *, model, config, reconnect):
            recorded["modalities"] = tuple(config.modalities)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def events(self):
            for raw in scripted:
                yield SimpleNamespace(raw=raw)

        async def stream_pcm(self, pcm, *, chunk_ms, realtime):
            return None

        async def commit(self, *, create_response):
            return None

        async def cancel_response(self, response_id):
            recorded["cancelled"] = response_id

        async def close(self):
            recorded["closed"] = True

    monkeypatch.setattr(cancel_probe, "DuplexClient", _FakeClient)
    monkeypatch.setattr(cancel_probe, "read_pcm16_wav", lambda path: b"\x00\x00")
    args = argparse.Namespace(
        url="ws://127.0.0.1:8099/v1/realtime?duplex=1",
        model="openbmb/MiniCPM-o-5_5",
        question_wav=Path("q.wav"),
        interrupt_wav=Path("i.wav"),
    )
    if should_pass:
        asyncio.run(cancel_probe.probe(args, False, modalities=modalities))
        assert recorded == {"modalities": modalities, "cancelled": "r1", "closed": True}
    else:
        with pytest.raises(AssertionError):
            asyncio.run(cancel_probe.probe(args, False, modalities=modalities))


@pytest.mark.parametrize(
    ("loader", "required_argv"),
    [
        (_load_demo_module, ["--input-wav", "q.wav"]),
        (
            _load_pair_demo_module,
            ["--input-wav-a", "a.wav", "--input-wav-b", "b.wav", "--output-dir-a", "oa", "--output-dir-b", "ob"],
        ),
        (_load_multi_demo_module, ["--input-wav", "q.wav"]),
        (_load_soft_interrupt_demo_module, ["--input-wav", "q.wav", "--output-dir", "out"]),
    ],
    ids=["scenarios", "demo_pair", "multi_session", "soft_interrupt"],
)
def test_realtime_duplex_drivers_keep_4_5_default_and_accept_5_5(monkeypatch, loader, required_argv):
    module = loader()
    monkeypatch.setattr(sys, "argv", ["driver.py", *required_argv])
    assert module.parse_args().model == "openbmb/MiniCPM-o-4_5"

    monkeypatch.setattr(sys, "argv", ["driver.py", *required_argv, "--model", "openbmb/MiniCPM-o-5_5"])
    assert module.parse_args().model == "openbmb/MiniCPM-o-5_5"
