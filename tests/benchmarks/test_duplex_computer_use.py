# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for benchmarks/duplex_computer_use: the scorer, and every path against a scripted server."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.duplex_computer_use import cli, paths, sweep, voice  # noqa: E402
from benchmarks.duplex_computer_use.episode import CORRECTION, FIRST, FOLLOW_UP, Episode  # noqa: E402
from benchmarks.duplex_computer_use.paths import PATHS, PathOptions, World  # noqa: E402
from benchmarks.duplex_computer_use.report import aggregate, markdown  # noqa: E402
from benchmarks.duplex_computer_use.screen import (  # noqa: E402
    COLOURS,
    HEIGHT,
    WIDTH,
    Screen,
    is_unreadable_click,
    parse_click_arguments,
    parse_clicks,
)
from benchmarks.duplex_computer_use.voice import longest_pause_s  # noqa: E402

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

FOLLOW_UPS = (1, 1)
SPEECH = {colour: 1000 * (index + 1) for index, colour in enumerate(COLOURS)}


def test_click_parser_reads_complete_clicks_only():
    assert parse_clicks("click(500, 1000) then Click( x=250.0 , y=0 )") == [(320.0, 480.0), (160.0, 0.0)]
    assert parse_clicks("click(50") == parse_clicks("I would click the blue square") == []
    assert parse_click_arguments('{"x": 1000, "y": 500}') == (640.0, 240.0)
    for bad in ('{"x": 1}', "[1, 2]", "nonsense", None, '{"x": "left", "y": 2}'):
        assert parse_click_arguments(bad) is None
    for huge in ("9" * 400, "1e999", "NaN"):
        assert parse_click_arguments(f'{{"x": {huge}, "y": 2}}') is None
    assert parse_clicks(f"click({'9' * 400}, 2)") == []


@pytest.mark.parametrize("text", ["click 5 00, 37 5", "click at 500, 300", "click(x: 500, y: 300)"])
def test_a_click_in_another_format_is_unreadable(text):
    assert is_unreadable_click(text)
    assert not is_unreadable_click("I will click the blue square, then click(500, 300)")


def test_every_square_moves_and_squares_never_overlap():
    screen = Screen(3)
    for _ in range(200):
        before = dict(screen.centres)
        screen.advance()
        for colour, (x, y) in screen.centres.items():
            assert screen.square_at(x, y) == colour
            assert screen.square_at(*before[colour]) != colour
            assert 0 < x < WIDTH and 0 < y < HEIGHT


def _miss_point(episode: Episode) -> tuple[float, float]:
    """An empty point of both the current and the previous layout."""
    for x in range(1, WIDTH, 40):
        for y in range(1, HEIGHT, 40):
            if episode.screen.square_at(x, y) is None and episode.screen.square_at(x, y, previous=True) is None:
                return x, y
    raise AssertionError("no empty point")


def test_episode_names_every_click_and_times_out():
    episode = Episode(1, timeout_s=10.0, follow_ups=FOLLOW_UPS)
    first, second = episode.first_colour, episode.second_colour
    other = next(colour for colour in COLOURS if colour not in {first, second})
    centre = lambda colour: episode.screen.centres[colour]  # noqa: E731

    assert episode.wants_speech == first
    assert episode.click(*centre(first), 1.0) == "before_instruction"
    episode.speak(ends_at=5.0)
    assert episode.click(*centre(other), 4.0) == episode.click(*centre(first), 4.5) == "during_speech"
    assert episode.click(*centre(other), 6.0) == "wrong_square"
    assert episode.click(*_miss_point(episode), 6.5) == "empty"
    old = centre(first)
    assert episode.click(*old, 7.0) == "hit"
    assert episode.click(*old, 7.5) == ("stale_position" if episode.screen.square_at(*old) != first else "hit")
    episode.tick(17.0)

    assert episode.wants_speech == second
    episode.speak(ends_at=20.0)
    assert episode.click(*centre(first), 19.0) == "during_speech"
    assert episode.click(*centre(first), 21.0) == "old_target"
    assert episode.click(*centre(second), 22.0) == "hit"
    assert episode.click(*centre(second), 25.0) == "hit"
    assert episode.done
    assert episode.click(1, 1, 26.0) == "after_end"

    assert [(t.kind, t.opened_at, t.closed_at, t.hit) for t in episode.opportunities] == [
        (FIRST, 5.0, 7.0, True),
        (FOLLOW_UP, 7.0, 17.0, False),
        (CORRECTION, 20.0, 22.0, True),
        (FOLLOW_UP, 22.0, 25.0, True),
    ]
    assert [t.clicks for t in episode.opportunities] == [
        ["wrong_square", "empty", "hit"],
        ["stale_position"],
        ["old_target", "hit"],
        ["hit"],
    ]


def test_a_late_click_after_the_deadline_does_not_rescue_the_target():
    episode = Episode(1, timeout_s=2.0, follow_ups=FOLLOW_UPS)
    episode.speak(ends_at=0.0)
    target = episode.screen.centres[episode.first_colour]
    assert episode.click(*target, 2.5) == "stale_position"
    assert not episode.opportunities[0].hit


def _baseline(name: str, tmp_path: Path, trials: int) -> dict:
    code = cli.main(["run", "--path", name, "--output-dir", str(tmp_path / name), "--trials", str(trials)])
    assert code == 0
    return json.loads((tmp_path / name / "result.json").read_text())


def test_baselines_bound_the_score(tmp_path, capsys):
    oracle, chance = _baseline("oracle", tmp_path, 20), _baseline("random", tmp_path, 150)
    assert all("tool_trace" not in r["summary"] for r in (oracle, chance))
    for kind, count in ((FIRST, 20), (FOLLOW_UP, 100), (CORRECTION, 20)):
        row = oracle["summary"]["kinds"][kind]
        assert (row["targets"], row["hits"], row["first_click_right"]) == (count, count, 1.0)
        assert row["hit_latency_p50_s"] == pytest.approx(1.0)
        row = chance["summary"]["kinds"][kind]
        assert row["hits"] / row["targets"] > 0.8
        assert row["first_click_right"] == pytest.approx(0.25, abs=0.08)

    capsys.readouterr()
    assert cli.main(["report", *(str(tmp_path / name / "result.json") for name in ("oracle", "random"))]) == 0
    table = capsys.readouterr().out
    assert "| oracle | a timer | first action | 20/20 | 100% (84% to 100%) | 1.0 | 1.00 s |" in table


def test_targets_a_broken_session_never_reached_are_misses():
    episode = Episode(1, follow_ups=FOLLOW_UPS)
    episode.speak(ends_at=0.0)
    episode.click(*episode.screen.centres[episode.first_colour], 2.0)
    trial = {"failure": "closed", "opportunities": [t.as_dict() for t in episode.opportunities], "trace": []}
    summary = aggregate([trial], follow_ups=FOLLOW_UPS)
    assert summary["failed_trials"] == 1
    assert [(row["hits"], row["misses"]) for row in summary["kinds"].values()] == [(1, 0), (0, 2), (0, 1)]
    assert summary["kinds"][FOLLOW_UP]["time_to_hit_p50_s"] is None
    result = {"config": {"path": "p", "follow_up_trigger": "t", "timeout_s": 10.0}, "summary": summary}
    assert "> 10 s" in markdown([result])


def test_longest_pause_counts_the_edges():
    loud, quiet = np.full(1600, 5000, "<i2").tobytes(), bytes(2 * 4800)
    assert longest_pause_s(loud + quiet + loud) == pytest.approx(0.3)
    assert longest_pause_s(loud + quiet) == pytest.approx(0.3)


def test_recordings_are_reused_and_a_foreign_one_has_no_text(tmp_path, monkeypatch):
    monkeypatch.setattr(voice, "_synthesize", lambda text: np.full(400 + len(text), 5000, "<i2").tobytes())
    _, made = voice.load_voice(tmp_path)
    assert made["correction-red.wav"]["text"] == "Now click the red square instead."
    voice.write_pcm16_wav(tmp_path / "correction-red.wav", bytes([1, 60]) * 900, sample_rate_hz=paths.SAMPLE_RATE)
    pcm, reused = voice.load_voice(tmp_path)
    assert pcm["correction"]["red"] == bytes([1, 60]) * 900
    assert reused["correction-red.wav"]["text"] is None
    assert {**reused, "correction-red.wav": None} == {**made, "correction-red.wav": None}


@pytest.mark.parametrize(("option", "count"), [("--trials", "0"), ("--trials", "-1"), ("--warmup", "-1")])
def test_a_run_cannot_lose_its_scored_trials(option, count, tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["run", "--path", "oracle", option, count, "--output-dir", str(tmp_path)])


def _find(jpeg_base64: str, colour: str) -> tuple[int, int]:
    pixels = np.asarray(Image.open(io.BytesIO(base64.b64decode(jpeg_base64.split(",", 1)[-1]))), dtype=int)
    rows, columns = np.nonzero(np.abs(pixels - np.array(COLOURS[colour])).sum(axis=2) < 90)
    return round(columns.mean() * 1000 / WIDTH), round(rows.mean() * 1000 / HEIGHT)


class _ScriptedServer:
    """Sees only what a model would: the frames, and speech whose loudness names the colour."""

    def __init__(self) -> None:
        self.events: asyncio.Queue[str] = asyncio.Queue()
        self.sent: list[dict] = []
        self.colour: str | None = None
        self.loud = False
        self.clicked: tuple[int, int] | None = None
        self.audio_us = 0
        self.responses = 0

    async def connect(self, url: str) -> _ScriptedServer:
        assert "duplex=1" in url
        return self

    async def recv(self) -> str:
        return await self.events.get()

    async def close(self) -> None:
        pass

    def emit(self, type_: str, **fields) -> None:
        self.events.put_nowait(json.dumps({"type": type_, **fields}))

    async def send(self, raw: str) -> None:
        message = json.loads(raw)
        self.sent.append(message)
        if message["type"] == "session.update":
            self.emit("session.created", session={"id": "s", **message["session"]})
        elif message["type"] == "session.close":
            self.emit("session.closed", reason="client")
        else:
            self.handle(message)

    def hear(self, message: dict) -> None:
        samples = np.frombuffer(base64.b64decode(message.get("audio") or ""), dtype="<i2")
        if not samples.size:
            return
        self.audio_us += samples.size * 1_000_000 // 16_000
        self.loud = bool(samples[-1])
        if peak := int(samples.max()):
            self.colour = next(colour for colour, level in SPEECH.items() if level == peak)

    def next_click(self, frame: str) -> tuple[int, int] | None:
        if self.colour is None or self.loud:
            return None
        point = _find(frame, self.colour)
        if point == self.clicked:
            return None
        self.clicked = point
        return point

    def respond(self, *, text: str | None = None, call: tuple[str, dict] | None = None) -> None:
        self.responses += 1
        rid = f"r{self.responses}"
        self.emit("response.created", response={"id": rid})
        if text is not None:
            half = len(text) // 2
            for delta in (text[:half], text[half:]):
                self.emit("response.output_text.delta", response_id=rid, delta=delta)
        if call is not None:
            item = {"type": "function_call", "call_id": f"c{rid}", "name": call[0], "arguments": json.dumps(call[1])}
            self.emit("response.output_item.done", response_id=rid, item=item)
        self.emit("response.done", response={"id": rid, "status": "completed"})

    def handle(self, message: dict) -> None:
        raise NotImplementedError


class _NativeServer(_ScriptedServer):
    def __init__(self, act) -> None:
        super().__init__()
        self.act = act

    def handle(self, message: dict) -> None:
        if message["type"] != "input_audio_buffer.append":
            return
        self.hear(message)
        if not (frames := message.get("video_frames")):
            return
        decision = self.act(self, frames[0]) or "listen"
        receipt = {"audio_end_us": self.audio_us, "decision": decision}
        if not message.get("audio"):
            receipt |= {"modality": "vision", "request_event_id": message["event_id"]}
        self.emit("input_audio_buffer.unit_done", **receipt)


def _click_in_text(server: _ScriptedServer, frame: str) -> str | None:
    if (point := server.next_click(frame)) is None:
        return None
    server.respond(text=f"click({point[0]}, {point[1]})")
    return "speak"


def _click_in_delegate(server: _ScriptedServer, frame: str) -> str | None:
    if (point := server.next_click(frame)) is None:
        return None
    server.respond(call=("delegate", {"query": f"click({point[0]}, {point[1]})"}))
    return "delegate"


def _click_with_tool(server: _ScriptedServer, frame: str) -> str | None:
    if (point := server.next_click(frame)) is None:
        return None
    server.respond(call=("click", {"x": point[0], "y": point[1]}))
    return "listen"


class _TurnServer(_ScriptedServer):
    """Server VAD and a tool loop. The first answer after each turn is words, to exercise the re-prompt."""

    def __init__(self, drop_request: int = 0) -> None:
        super().__init__()
        self.images: dict[str, str] = {}
        self.outputs_open = 0
        self.requests = 0
        self.drop_request = drop_request

    def handle(self, message: dict) -> None:
        if message["type"] == "input_audio_buffer.append":
            was_loud = self.loud
            self.hear(message)
            if self.loud and not was_loud:
                self.emit("input_audio_buffer.speech_started")
            elif was_loud and not self.loud:
                self.emit("input_audio_buffer.speech_stopped")
                self.respond(text="On it.")
        elif message["type"] == "conversation.item.create":
            item = message["item"]
            if item["type"] == "function_call_output":
                self.outputs_open -= 1
                return
            assert self.outputs_open == 0, "an image landed between a call and its result"
            self.images[item["id"]] = item["content"][0]["image_url"]
        elif message["type"] == "response.create":
            assert self.outputs_open == 0 and self.colour is not None
            self.requests += 1
            if self.requests == self.drop_request:
                return
            x, y = _find(list(self.images.values())[-1], self.colour)
            self.outputs_open += 1
            self.respond(call=("click", {"x": x, "y": y}))


def _voice() -> dict[str, dict[str, bytes]]:
    tone = {colour: np.full(4800, level, "<i2").tobytes() for colour, level in SPEECH.items()}
    return {"first": tone, "correction": tone}


def _play(path: str, server: _ScriptedServer, monkeypatch, *, timeout_s: float = 3.0, **kwargs) -> tuple[World, dict]:
    monkeypatch.setattr(paths, "LEAD_IN_S", 0.2)
    options = PathOptions(
        url="ws://test/v1/realtime",
        model="m",
        frame_interval_ms=200,
        reprompt_s=0.1,
        frame_mode=kwargs.pop("frame_mode", "paired"),
    )
    world = World(Episode(7, timeout_s=timeout_s, follow_ups=FOLLOW_UPS))
    session = PATHS[path](options, world, connect=server.connect, **kwargs)
    asyncio.run(asyncio.wait_for(session.run(_voice()), 30))
    trial = {"failure": None, "opportunities": [t.as_dict() for t in world.episode.opportunities], "trace": world.trace}
    json.dumps(trial)
    return world, aggregate([trial], follow_ups=FOLLOW_UPS, tool_trace=PATHS[path].tool_trace)


@pytest.mark.parametrize("frame_mode", ["paired", "standalone"])
@pytest.mark.parametrize(("path", "act"), [("minicpmo", _click_in_text), ("sage", _click_in_delegate)])
def test_native_paths_hit_every_target_and_name_the_frame(path, act, frame_mode, monkeypatch):
    server = _NativeServer(act)
    world, summary = _play(path, server, monkeypatch, frame_mode=frame_mode)
    assert summary["clicks"]["outcomes"] == {"hit": 4, "during_speech": 1}
    assert all(row["first_click_right"] == 1.0 for row in summary["kinds"].values())
    clicks = [row for row in world.trace if row["kind"] == "click" and row["outcome"] == "hit"]
    assert [click["unit_frame_layout"] for click in clicks] == [click["layout"] for click in clicks] == [0, 1, 2, 3]
    assert all(0 <= click["unit_frame_age_s"] < 0.2 for click in clicks)
    if path == "sage":
        outputs = [m["item"]["output"] for m in server.sent if m["type"] == "conversation.item.create"]
        assert set(outputs) == {"ok"}


@pytest.mark.parametrize("frame_mode", ["paired", "standalone"])
def test_native_tool_path_clicks_with_calls_and_never_prompts_the_model(frame_mode, monkeypatch):
    server = _NativeServer(_click_with_tool)
    world, summary = _play("native-tools", server, monkeypatch, frame_mode=frame_mode)
    assert summary["clicks"]["outcomes"] == {"hit": 4, "during_speech": 1}
    assert all(row["first_click_right"] == 1.0 for row in summary["kinds"].values())
    assert summary["clicks"]["with_known_frame"] == summary["reprompts"] == 0
    assert {row["source"] for row in world.trace if row["kind"] == "click"} == {"tool"}
    assert "response.create" not in {message["type"] for message in server.sent}
    items = [message["item"] for message in server.sent if message["type"] == "conversation.item.create"]
    assert [(item["call_id"], item["output"]) for item in items[:5]] == [(f"cr{n}", "ok") for n in range(1, 6)]


@pytest.mark.parametrize("path", ["native-tools", "qwen-vad"])
def test_a_call_without_a_click_is_answered_but_not_applied(path, monkeypatch):
    def act(server: _ScriptedServer, frame: str) -> str | None:
        if not server.responses:
            server.respond(call=("click", {"x": 5}))
            server.respond(call=("scroll", {"x": 5, "y": 5}))
        return None

    server = _NativeServer(act)
    if path == "qwen-vad":
        monkeypatch.setattr(server, "handle", lambda message: act(server, ""))
    _, summary = _play(path, server, monkeypatch, timeout_s=0.3)
    assert (summary["clicks"]["total"], summary["unusable_actions"]) == (0, 2)
    outputs = [m["item"]["call_id"] for m in server.sent if m.get("item", {}).get("type") == "function_call_output"]
    assert outputs == ["cr1", "cr2"]


@pytest.mark.parametrize(
    ("path", "act"), [("sage", _click_in_delegate), ("native-tools", _click_with_tool), ("qwen-vad", None)]
)
def test_a_repeat_the_server_held_back_is_not_a_click(path, act, monkeypatch):
    server = _NativeServer(act) if act else _TurnServer()
    respond = server.respond

    def respond_and_hold_back_a_repeat(*, text: str | None = None, call: tuple[str, dict] | None = None) -> None:
        respond(text=text, call=call)
        if call is not None:
            repeat = {"name": call[0], "arguments": json.dumps(call[1])}
            server.emit("duplex.function_call.suppressed", event=repeat)

    monkeypatch.setattr(server, "respond", respond_and_hold_back_a_repeat)
    world, summary = _play(path, server, monkeypatch)
    assert "duplex.function_call.suppressed" in {row["event"]["type"] for row in world.trace if "event" in row}
    assert [row["hits"] for row in summary["kinds"].values()] == [1, 2, 1]
    assert all(row["first_click_right"] == 1.0 for row in summary["kinds"].values())
    assert "stale_position" not in summary["clicks"]["outcomes"]


def test_silent_model_misses_everything_without_failing(monkeypatch):
    _, summary = _play("minicpmo", _NativeServer(lambda server, frame: None), monkeypatch, timeout_s=0.3)
    assert summary["failed_trials"] == 0
    assert [row["misses"] for row in summary["kinds"].values()] == [1, 2, 1]


def test_planner_clicks_on_its_own_frames_and_a_new_delegate_replaces_the_task(monkeypatch):
    delegated: list[str] = []

    def act(server: _ScriptedServer, frame: str) -> str | None:
        if server.loud or server.colour is None or server.colour in delegated:
            return None
        delegated.append(server.colour)
        server.respond(call=("delegate", {"query": f"click the {server.colour} square"}))
        return "delegate"

    async def create(*, model, messages, **kwargs):
        image, text = messages[0]["content"]
        await asyncio.sleep(0.05)
        colour = next(colour for colour in COLOURS if f"the {colour} square" in text["text"])
        x, y = _find(image["image_url"]["url"], colour)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f"click({x}, {y})"))])

    planner = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    server = _NativeServer(act)
    world, summary = _play("sage-planner", server, monkeypatch, planner=planner)
    assert [row["hits"] for row in summary["kinds"].values()] == [1, 2, 1]
    assert [row["text"] for row in world.trace if row["kind"] == "delegated_task"] == [
        f"click the {world.episode.first_colour} square",
        f"click the {world.episode.second_colour} square",
    ]
    assert {row["source"] for row in world.trace if row["kind"] == "click"} == {"planner"}


def test_qwen_path_loops_on_fresh_images_and_counts_reprompts(monkeypatch):
    server = _TurnServer()
    _, summary = _play("qwen-vad", server, monkeypatch)
    assert [row["hits"] for row in summary["kinds"].values()] == [1, 2, 1]
    assert summary["reprompts"] == 2
    assert summary["errors"] == 0
    assert "conversation.item.delete" not in {message["type"] for message in server.sent}


def test_qwen_path_asks_again_when_the_server_drops_a_request(monkeypatch):
    _, summary = _play("qwen-vad", _TurnServer(drop_request=2), monkeypatch)
    assert [row["hits"] for row in summary["kinds"].values()] == [1, 2, 1]
    assert summary["errors"] == 1


@pytest.mark.parametrize("path", ["sage", "native-tools"])
def test_a_click_said_aloud_instead_of_called_is_not_an_action(path, monkeypatch):
    world, summary = _play(path, _NativeServer(_click_in_text), monkeypatch, timeout_s=0.3)
    assert summary["clicks"]["outcomes"] == {}
    assert "unusable_action" in {row["kind"] for row in world.trace}


def test_a_click_in_the_wrong_format_is_counted(monkeypatch):
    def act(server: _ScriptedServer, frame: str) -> str | None:
        if (point := server.next_click(frame)) is None:
            return None
        server.respond(text=f"click {' '.join(str(point[0]))}, {' '.join(str(point[1]))}")
        return "speak"

    world, summary = _play("minicpmo", _NativeServer(act), monkeypatch, timeout_s=0.5)
    assert summary["clicks"]["total"] == 0
    assert summary["unusable_actions"] == sum(row["kind"] == "unusable_action" for row in world.trace) > 0


def test_each_path_keeps_the_default_instructions_of_its_model():
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import MiniCPMO45DuplexPolicy
    from vllm_omni.model_executor.models.sage_interaction.duplex.delegation import SAGE_INTERACTION_DEFAULT_INSTRUCTIONS

    default, _ = MiniCPMO45DuplexPolicy.session_context_texts(None, False)
    prompt, _ = MiniCPMO45DuplexPolicy.session_context_texts(PATHS["minicpmo"].instructions, False)
    assert prompt.startswith(default + "\n\n")
    for path in ("sage", "sage-planner"):
        assert PATHS[path].instructions.startswith(SAGE_INTERACTION_DEFAULT_INSTRUCTIONS + "\n\n")


def test_a_dead_planner_fails_the_trial(monkeypatch):
    async def create(**kwargs):
        raise ConnectionError("no planner here")

    monkeypatch.setattr(paths.SagePlannerPath, "idle_s", 0.01)
    planner = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(ConnectionError, match="no planner here"):
        _play("sage-planner", _NativeServer(_click_in_delegate), monkeypatch, planner=planner)


def test_a_session_that_stops_taking_audio_times_out(monkeypatch):
    async def stuck(self, *args, **kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(paths.DuplexClient, "append_audio", stuck)
    monkeypatch.setattr(paths, "_SESSION_MARGIN_S", 0.2)
    with pytest.raises(TimeoutError):
        _play("minicpmo", _NativeServer(lambda server, frame: None), monkeypatch, timeout_s=0.1)


def test_a_dropped_session_is_reported_as_a_failed_trial(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_voice", lambda directory: (_voice(), {}))
    monkeypatch.setattr(paths, "LEAD_IN_S", 0.0)
    server = _NativeServer(lambda server, frame: server.emit("session.closed", reason="gone"))
    monkeypatch.setattr(paths.DuplexClient, "_default_connect", lambda self, url: server.connect(url))
    argv = [
        "run",
        "--path",
        "minicpmo",
        "--model",
        "m",
        "--output-dir",
        str(tmp_path),
        "--trials",
        "1",
        "--warmup",
        "0",
    ]
    assert cli.main(argv) == 1
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["summary"]["failed_trials"] == 1
    assert result["config"]["instructions"] == PATHS["minicpmo"].instructions
    trial = json.loads((tmp_path / "trial-0.json").read_text())
    assert trial["trace"][0]["session_id"] == "s"


def test_failed_handshake_has_no_session_id(tmp_path, monkeypatch):
    async def refuse(url):
        raise ConnectionError("handshake failed")

    monkeypatch.setattr(cli, "load_voice", lambda directory: (_voice(), {}))
    args = cli._parser().parse_args(
        [
            "run",
            "--path",
            "native-tools",
            "--model",
            "mock",
            "--output-dir",
            str(tmp_path),
            "--trials",
            "1",
            "--warmup",
            "0",
        ]
    )
    asyncio.run(cli.run_path(args, connect=refuse))
    trial = json.loads((tmp_path / "trial-0.json").read_text())
    assert trial["failure"]
    assert not any(r["kind"] == "session_started" for r in trial["trace"])


def test_a_model_without_tools_refuses_the_session_and_fails_the_trial(tmp_path, monkeypatch):
    from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError, validate_session_tools
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import MiniCPMO45DuplexPlugin

    capabilities = MiniCPMO45DuplexPlugin(lambda audio, rate, fmt, speed: None).capabilities(max_sessions=1)

    class Refusing(_NativeServer):
        async def send(self, raw: str) -> None:
            message = json.loads(raw)
            with pytest.raises(DuplexRuntimeConfigError) as refusal:
                validate_session_tools(capabilities, message["session"]["extra_body"])
            self.emit("error", error={"code": refusal.value.code, "message": str(refusal.value)})

    monkeypatch.setattr(cli, "load_voice", lambda directory: (_voice(), {}))
    server = Refusing(_click_with_tool)
    monkeypatch.setattr(paths.DuplexClient, "_default_connect", lambda self, url: server.connect(url))
    argv = ["run", "--path", "native-tools", "--model", "m", "--output-dir", str(tmp_path), "--trials", "1"]
    assert cli.main([*argv, "--warmup", "0"]) == 1
    assert "does not support tools" in json.loads((tmp_path / "trial-0.json").read_text())["failure"]


@pytest.mark.parametrize("path", sorted(PATHS))
def test_the_real_plugins_accept_each_session(path):
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.plugin import validate_session_tools
    from vllm_omni.engine.duplex.session.input_clock import check_input_clock_supported
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import MiniCPMO45DuplexPlugin
    from vllm_omni.model_executor.models.nemotron_voicechat.duplex.plugin import NemotronVoiceChatDuplexPlugin
    from vllm_omni.model_executor.models.qwen3_omni.duplex.plugin import Qwen3OmniDuplexPlugin
    from vllm_omni.model_executor.models.sage_interaction.duplex.plugin import SageInteractionDuplexPlugin

    plugin_type = {
        "minicpmo": MiniCPMO45DuplexPlugin,
        "native-tools": NemotronVoiceChatDuplexPlugin,
        "qwen-vad": Qwen3OmniDuplexPlugin,
    }.get(path, SageInteractionDuplexPlugin)
    plugin = plugin_type(lambda audio, rate, fmt, speed: None)
    options = PathOptions(
        url="ws://test",
        model="m",
        unit_receipts=path != "native-tools",
        ref_audio="data:audio/wav;base64,AA==",
        planner_url="http://test",
    )
    session = PATHS[path](options, World(Episode(0)))
    config = DuplexSessionConfig.from_realtime(session.client.config.to_session_payload(model="m"), model="m")
    plugin.validate_client_extra_body(config.extra_body)
    validate_session_tools(plugin.capabilities(max_sessions=1), config.extra_body)
    check_input_clock_supported(plugin, config.extra_body)
    assert config.instructions == PATHS[path].instructions
    assert (config.extra_body.get("realtime_turn_detection") is not None) == (path == "qwen-vad")


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_concurrent_served_waves(n, tmp_path, monkeypatch):
    """Each invocation gets a separate world. A failed session cannot cancel its siblings."""
    active: set[int] = set()
    waves: list[list[int]] = []
    worlds: list[World] = []
    monkeypatch.setattr(cli, "load_voice", lambda directory: (_voice(), {}))

    async def run(self, voice):
        index = len(worlds)
        worlds.append(self.world)
        if not active:
            waves.append([])
        active.add(index)
        waves[-1].append(index)
        self.world.note("microphone_started")
        try:
            await asyncio.sleep(0)
            if index == 1:
                raise RuntimeError("isolated failure")
        finally:
            active.remove(index)
            self.world.note("session_stopping")

    monkeypatch.setattr(PATHS["native-tools"], "run", run)
    args = cli._parser().parse_args(
        [
            "run",
            "--path",
            "native-tools",
            "--model",
            "mock",
            "--output-dir",
            str(tmp_path),
            "--concurrency",
            str(n),
            "--trials",
            str(n + 1),
            "--warmup",
            "1",
            "--seed",
            "42",
        ]
    )
    result = asyncio.run(cli.run_path(args))
    assert waves == [[0], list(range(1, n + 1)), [n + 1]]
    assert len({id(world.episode) for world in worlds}) == n + 2
    assert result["config"]["seeds"] == list(range(42, 43 + n))
    assert result["summary"]["failed_trials"] == 1
    assert result["summary"]["trials"] == n + 1
    assert result["session_overlap"]["peak_sessions"] == n
    assert "isolated failure" in json.loads((tmp_path / "trial-42.json").read_text())["failure"]
    for index in range(1, n + 1):
        row = json.loads((tmp_path / f"trial-{42 + index}.json").read_text())
        assert row["failure"] is None
        if n > 1:
            assert (row["wave"], row["slot"]) == divmod(index, n)


def test_measured_overlap_excludes_connect_failures_and_gaps():
    def window(start, stop):
        return {"trace": [{"kind": "microphone_started", "at_s": start}, {"kind": "session_stopping", "at_s": stop}]}

    rows = [window(0, 4), window(2, 5), window(7, 10), window(10, 12), {"trace": []}]
    assert cli.session_overlap(rows, 2) == {
        "measured_sessions": 4,
        "peak_sessions": 2,
        "active_s": 10,
        "at_requested_concurrency_s": 2,
        "at_requested_concurrency_fraction": 0.2,
    }
    assert cli.session_overlap([{"trace": []}], 2)["at_requested_concurrency_fraction"] is None


@pytest.mark.parametrize(("path", "n"), [("oracle", "2"), ("native-tools", "0"), ("native-tools", "-1")])
def test_invalid_concurrency(path, n, tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["run", "--path", path, "--model", "mock", "--concurrency", n, "--output-dir", str(tmp_path)])


@pytest.mark.parametrize("drop_receipt", [False, True])
def test_concurrent_native_tools_keep_sessions_separate(tmp_path, monkeypatch, drop_receipt):
    servers: list[_NativeServer] = []
    calls = {}
    units = {}
    missing = {("session-0", 3_000_000)} if drop_receipt else set()

    class TracedServer(_NativeServer):
        def __init__(self, session_id):
            super().__init__(_click_with_tool)
            self.session_id = session_id
            self.seq = 0

        def emit(self, type_: str, **fields) -> None:
            if type_ == "session.created":
                fields["session"].update(session_id=self.session_id, private_field="handshake-only")
            elif type_ == "response.output_item.done":
                item = fields["item"]
                calls[self.session_id, item["call_id"]] = paths.parse_click_arguments(item["arguments"])
            elif type_ == "input_audio_buffer.unit_done":
                self.seq += 1
                key = (self.session_id, fields["audio_end_us"])
                units[key] = self.seq
                if key in missing:
                    return
            super().emit(type_, **fields)

    async def connect(url):
        server = TracedServer(f"session-{len(servers)}")
        servers.append(server)
        return await server.connect(url)

    monkeypatch.setattr(cli, "load_voice", lambda directory: (_voice(), {}))
    monkeypatch.setattr(paths, "LEAD_IN_S", 0.2)
    args = cli._parser().parse_args(
        [
            "run",
            "--path",
            "native-tools",
            "--model",
            "mock",
            "--output-dir",
            str(tmp_path),
            "--concurrency",
            "2",
            "--trials",
            "2",
            "--warmup",
            "0",
        ]
    )
    result = asyncio.run(cli.run_path(args, connect=connect))
    assert len(servers) == 2
    assert result["session_overlap"]["peak_sessions"] == 2
    assert result["summary"]["clicks"]["with_known_frame"] == 0
    assert all(row["misses"] == 0 for row in result["summary"]["kinds"].values())
    for server in servers:
        replies = [msg["item"] for msg in server.sent if msg["type"] == "conversation.item.create"]
        assert len(replies) == 7
        assert [r["call_id"] for r in replies] == [f"cr{i}" for i in range(1, 8)]

    clicks = {}
    received = set()
    for seed in (0, 1):
        raw = (tmp_path / f"trial-{seed}.json").read_text()
        assert "handshake-only" not in raw
        trial = json.loads(raw)
        assert trial["seed"] == seed
        trace = trial["trace"]
        sessions = [r for r in trace if r["kind"] == "session_started"]
        assert len(sessions) == 1
        assert set(sessions[0]) == {"kind", "at_s", "session_id"}
        sid = sessions[0]["session_id"]
        for row in trace:
            if row["kind"] == "click":
                clicks[sid, row["call_id"]] = (row["x"], row["y"])
            event = row.get("event", {})
            if event.get("type") == "input_audio_buffer.unit_done":
                received.add((sid, event["audio_end_us"]))
    assert len(clicks) == 14 and clicks == calls
    assert received == units.keys() - missing
    joined = {key: seq if key in received else None for key, seq in units.items()}
    assert [joined["session-0", t * 1_000_000] for t in (2, 3, 4)] == [2, None if drop_receipt else 3, 4]
    assert [joined["session-1", t * 1_000_000] for t in (2, 3, 4)] == [2, 3, 4]


def test_tool_trace_preserves_neutral_results_and_tracks_moved_layout():
    world = World(Episode(3, timeout_s=60))
    path = PATHS["native-tools"](PathOptions(url="ws://test", model="mock"), world)
    sent = []

    async def send(call_id, result):
        sent.append((call_id, result))

    async def append(pcm, *, video_frames):
        assert len(video_frames) == 1

    path.client = SimpleNamespace(send_function_call_output=send, append_audio=append)
    world.episode.speak(ends_at=paths.time.monotonic())
    _, initial = world.capture("camera")

    async def click(call_id, point):
        x, y = point
        args = {"x": round(x * 1000 / WIDTH), "y": round(y * 1000 / HEIGHT)}
        await path._on_click_call({"call_id": call_id, "name": "click", "arguments": args})

    async def play():
        await path._on_click_call({"call_id": "invalid", "name": "click", "arguments": {"y": 2}})
        await click("miss", _miss_point(world.episode))
        first = world.episode.screen.centres[world.episode.target]
        await click("first", first)
        await path.send_input(bytes(6400), end_us=1_000_000, frame=True)
        moved = next(row for row in world.trace if row["kind"] == "frame" and row["layout"] == 1)
        world.capture("camera")
        await click("stale", first)
        await click("retry", world.episode.screen.centres[world.episode.target])
        return moved

    moved = asyncio.run(play())
    calls = {row["call_id"]: row for row in world.trace if "call_id" in row}
    assert sent == [(name, "ok") for name in ("invalid", "miss", "first", "stale", "retry")]
    assert calls["invalid"]["kind"] == "unusable_action"
    assert calls["miss"]["outcome"] == "empty"
    assert calls["stale"]["outcome"] == "stale_position"
    assert calls["first"]["layout"] == initial["layout"]
    assert calls["first"]["moved_to_layout"] == moved["layout"] == calls["retry"]["layout"]
    assert calls["first"]["first_frame_id"] == moved["id"]
    assert calls["first"]["first_frame_at_s"] == moved["at_s"]
    assert all(row["result_sent_at_s"] >= row["at_s"] for row in calls.values())
    assert all("first_frame_id" not in calls[k] for k in ("invalid", "miss", "stale", "retry"))
    summary = aggregate([cli._trial(3, world, None)], follow_ups=(3, 2), tool_trace=PATHS["native-tools"].tool_trace)
    assert summary["tool_trace"] == {"calls": 5, "rejected": 1, "results_sent": 5, "verified_silent_hits": 1}
    assert summary["clicks"]["with_known_frame"] == 0


def test_unseen_layout_or_timeout_cannot_supply_a_follow_up_frame():
    world = World(Episode(3, timeout_s=60))
    world.episode.speak(ends_at=paths.time.monotonic())
    for cid in ("one", "two"):
        row = world.click(world.episode.screen.centres[world.episode.target], "tool", call_id=cid)
        row["result_sent_at_s"] = row["at_s"]
    world.episode.tick(world.episode.opportunities[-1].deadline)
    world.capture("camera")
    assert all("first_frame_id" not in row for row in world.trace)
    summary = aggregate([cli._trial(3, world, None)], follow_ups=(3, 2), tool_trace=PATHS["native-tools"].tool_trace)
    assert summary["kinds"][FOLLOW_UP]["hits"] == 1
    assert summary["tool_trace"]["verified_silent_hits"] == 0


def test_tool_trace_does_not_claim_failed_send():
    world = World(Episode(3))
    path = PATHS["native-tools"](PathOptions(url="ws://test", model="mock"), world)

    async def send(call_id, result):
        raise ConnectionError("closed")

    path.client = SimpleNamespace(send_function_call_output=send)
    with pytest.raises(ConnectionError):
        asyncio.run(path._on_click_call({"call_id": "broken", "name": "click", "arguments": {}}))
    assert world.trace[-1]["call_id"] == "broken"
    assert "result_sent_at_s" not in world.trace[-1]
    summary = aggregate([cli._trial(3, world, "closed")], follow_ups=(3, 2), tool_trace=path.tool_trace)
    assert summary["tool_trace"] == {"calls": 1, "results_sent": 0, "rejected": 1, "verified_silent_hits": 0}


@pytest.mark.parametrize("mode", ["paired", "standalone"])
@pytest.mark.parametrize("order", ["success", "no_frame", "in_flight", "failed", "late_result"])
def test_tool_trace_requires_ordered_send_completions(mode, order, monkeypatch):
    """Hold the monotonic clock fixed so an early second hit cannot win a timestamp tie."""
    monkeypatch.setattr(paths, "time", SimpleNamespace(monotonic=lambda: 5.0))
    world = World(Episode(3))
    path = PATHS["native-tools"](PathOptions(url="ws://test", model="mock", frame_mode=mode), world)
    world.episode.speak(ends_at=4.0)

    async def click(call_id):
        x, y = world.episode.screen.centres[world.episode.target]
        args = {"x": round(x * 1000 / WIDTH), "y": round(y * 1000 / HEIGHT)}
        await path._on_click_call({"name": "click", "call_id": call_id, "arguments": args})

    async def send_frame():
        await path.send_input(bytes(6400), end_us=1_000_000, frame=True)

    async def reply(call_id, result):
        assert result == "ok"
        if order == "late_result" and call_id == "a":
            await send_frame()

    async def send(message):
        if order == "failed":
            raise ConnectionError("frame not sent")
        if order == "in_flight":
            await click("b")

    async def append(pcm, *, video_frames=None):
        if video_frames:
            await send({"video_frames": video_frames})

    path.client = SimpleNamespace(send_function_call_output=reply, append_audio=append, send=send)

    async def play():
        await click("a")
        if order == "failed":
            with pytest.raises(ConnectionError):
                await send_frame()
        elif order not in ("no_frame", "late_result"):
            await send_frame()
        if order != "in_flight":
            await click("b")

    asyncio.run(play())
    summary = aggregate([cli._trial(3, world, None)], follow_ups=(3, 2), tool_trace=PATHS["native-tools"].tool_trace)
    assert summary["kinds"][FOLLOW_UP]["hits"] == 1
    assert summary["tool_trace"]["verified_silent_hits"] == int(order == "success")
    assert sum(r["kind"] == "frame_sent" for r in world.trace) == int(order not in ("failed", "no_frame"))


@pytest.mark.parametrize("path", ["native-tools", "qwen-vad"])
def test_tool_measurement_in_result_json(tmp_path, monkeypatch, path):
    server = _TurnServer() if path == "qwen-vad" else _NativeServer(lambda server, frame: None)
    monkeypatch.setattr(cli, "load_voice", lambda directory: (_voice(), {}))
    monkeypatch.setattr(cli, "_FOLLOW_UPS", FOLLOW_UPS)
    monkeypatch.setattr(paths, "LEAD_IN_S", 0.2)
    args = cli._parser().parse_args(
        [
            "run",
            "--path",
            path,
            "--model",
            "mock",
            "--output-dir",
            str(tmp_path),
            "--seed",
            "7",
            "--trials",
            "1",
            "--warmup",
            "0",
            "--timeout-s",
            "0.3" if path == "native-tools" else "5",
        ]
    )
    asyncio.run(cli.run_path(args, connect=server.connect))
    summary = json.loads((tmp_path / "result.json").read_text())["summary"]
    assert summary["failed_trials"] == 0
    calls = sum(m.get("item", {}).get("type") == "function_call_output" for m in server.sent)
    trace = summary["tool_trace"]
    assert trace["calls"] == trace["results_sent"] == calls
    assert trace["rejected"] == 0
    if path == "native-tools":
        assert calls == 0
        assert "no click tool calls recorded" in (tmp_path / "result.md").read_text()
        assert summary["kinds"][FOLLOW_UP]["misses"] == 2
        assert trace["verified_silent_hits"] == 0
    else:
        assert calls > 0
        assert summary["kinds"][FOLLOW_UP]["hits"] == 2
        assert trace["verified_silent_hits"] is None


@pytest.mark.parametrize("path", sorted(PATHS))
def test_empty_click_measurements_follow_path_capability(path):
    trial = {"trace": [], "opportunities": [], "failure": "connection closed"}
    summary = aggregate([trial], follow_ups=FOLLOW_UPS, tool_trace=PATHS[path].tool_trace)
    assert summary["failed_trials"] == 1
    if path in ("native-tools", "qwen-vad"):
        assert summary["tool_trace"] == {
            "calls": 0,
            "results_sent": 0,
            "rejected": 0,
            "verified_silent_hits": 0 if path == "native-tools" else None,
        }
    else:
        assert "tool_trace" not in summary


def test_tool_measurements_are_session_local():
    first = {
        "failure": None,
        "trace": [
            {"kind": "click", "call_id": "1", "layout": 0, "outcome": "hit", "result_sent_at_s": 0.0},
            {"kind": "tool_result_sent", "for_call_id": "1", "moved_to_layout": 1},
            {"kind": "frame_sent", "layout": 1},
        ],
        "opportunities": [],
    }
    second = {
        "failure": None,
        "trace": [
            {"kind": "click", "call_id": "1", "layout": 1, "outcome": "hit", "result_sent_at_s": 1.0},
        ],
        "opportunities": [
            {
                "kind": FOLLOW_UP,
                "layout": 1,
                "hit": True,
                "clicks": ["hit"],
                "opened_at": 0.0,
                "closed_at": 1.0,
                "first_frame_at": None,
            }
        ],
    }
    empty: dict[str, object] = {"failure": None, "trace": [], "opportunities": []}
    summary = aggregate([first, empty, second], follow_ups=FOLLOW_UPS, tool_trace=PATHS["native-tools"].tool_trace)
    assert summary["kinds"][FOLLOW_UP]["targets"] == 6
    assert summary["tool_trace"] == {"calls": 2, "results_sent": 2, "rejected": 0, "verified_silent_hits": 0}


@pytest.mark.parametrize(("fps", "expected"), [(4, 40), (5, 50), (2.5, 25), (15, 150)])
def test_sweep_paces_frames_independently_of_audio(monkeypatch, fps, expected):
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now

    async def sleep(delay):
        due = clock.now + delay
        if clock.now == 0:
            clock.now = 0.01
            path.world.click(episode.screen.centres[episode.first_colour], "tool", call_id="first")
        clock.now = due

    monkeypatch.setattr(sweep, "time", clock)
    monkeypatch.setattr(paths, "time", clock)
    monkeypatch.setattr(sweep, "asyncio", SimpleNamespace(sleep=sleep))
    episode = sweep.SilentEpisode(3, 1, 10, 0)
    path = sweep.SweepPath(PathOptions(url="ws://test", model="mock", frame_mode="standalone"), episode, fps)
    audio = []
    frames = []

    async def append(pcm):
        assert len(pcm) == 6400
        audio.append(clock.now)

    async def send(event):
        assert "audio" not in event and len(event["video_frames"]) == 1
        frames.append(clock.now)

    path.client = SimpleNamespace(append_audio=append, send=send)
    episode.speak(ends_at=0)
    asyncio.run(path._stream(_voice()))
    assert audio == pytest.approx([i / 5 for i in range(1, 51)])
    assert frames == pytest.approx([i / fps for i in range(1, expected + 1)])
    assert episode.done and episode.wants_speech is None
    result = sweep.window_metrics(path.world, 0.01, 10, 0)
    assert result["audio_chunks"] == 50 and result["frames_sent"] == expected
    assert result["unmatched"] == expected and result["live_receipt_p50_ms"] is None
    assert result["ordered_hits_per_s"] == 0


def test_sweep_skips_frame_encoded_at_window_end(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now
    episode = sweep.SilentEpisode(3, 1, 0.25, 0.5)
    path = sweep.SweepPath(PathOptions(url="ws://test", model="mock", frame_mode="standalone"), episode, 5)
    jpeg = Screen.jpeg

    async def sleep(delay):
        clock.now += delay

    def slow_jpeg(screen):
        data = jpeg(screen)
        clock.now = 0.25
        return data

    async def append(pcm):
        assert clock.now == pytest.approx(0.2)

    async def send(event):
        pytest.fail("frame sent during drain")

    monkeypatch.setattr(sweep, "time", clock)
    monkeypatch.setattr(paths, "time", clock)
    monkeypatch.setattr(sweep, "asyncio", SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(Screen, "jpeg", slow_jpeg)
    path.client = SimpleNamespace(append_audio=append, send=send)
    episode.speak(ends_at=0)
    path.world.click(episode.screen.centres[episode.first_colour], "tool", call_id="first")
    asyncio.run(path._stream(_voice()))
    assert path.world.frames == 1 and not path._frames
    assert episode.done and clock.now == pytest.approx(0.75)


def test_sweep_counts_matched_receipts_and_ordered_hits_in_window_only():
    episode = sweep.SilentEpisode(3, 2, 10, 2)
    world = World(episode)
    episode.speak(ends_at=0)

    def hit(at):
        layout = episode.screen.layout
        outcome = episode.click(*episode.screen.centres[episode.target], at)
        world.note("click", at, call_id=str(layout), outcome=outcome, layout=layout)

    def receipt(key, at, modality="vision"):
        world.note(
            "server_event",
            at,
            event={"type": "input_audio_buffer.unit_done", "modality": modality, "request_event_id": key},
        )

    world.note("frame_sent", 0.8, frame_id="pre", send_started_s=0.7, layout=0)
    hit(1)
    world.note("tool_result_sent", 1.1, moved_to_layout=1)
    receipt("pre", 1.15)
    world.note("frame_sent", 1.3, frame_id="a", send_started_s=1.2, layout=1)
    receipt("a", 1.4)
    receipt("a", 1.5)
    hit(1.6)
    world.note("frame_sent", 2, frame_id="b", send_started_s=1.9, layout=2)
    hit(2.1)
    world.note("frame_sent", 3, frame_id="c", send_started_s=2.9, layout=3)
    receipt("c", 3.2, "audio")
    receipt("other", 4)
    receipt("b", 11)
    hit(11)
    receipt("c", 13)
    r = sweep.window_metrics(world, 1, 10, 2)
    assert (r["frames_sent"], r["matched_receipts"], r["late_receipts"], r["unmatched"]) == (3, 1, 1, 1)
    assert r["live_receipt_p50_ms"] == pytest.approx(200)
    assert r["live_receipt_p90_ms"] == pytest.approx(200)
    assert r["raw_hits"] == 2 and r["ordered_hits"] == 1
    assert r["ordered_hits_per_s"] == r["receipts_per_s"] == 0.1
    assert r["sends_per_s"] == 0.3


@pytest.mark.parametrize(
    ("flag", "value"),
    [("--fps", "0"), ("--fps", "nan"), ("--window-s", "inf"), ("--drain-s", "-1"), ("--timeout-s", "0")],
)
def test_sweep_rejects_invalid_timing(tmp_path, flag, value):
    with pytest.raises(SystemExit):
        cli.main(["sweep", "--model", "mock", "--output-dir", str(tmp_path), "--fps", "5", flag, value])


@pytest.mark.parametrize("silent", [True, False])
def test_sweep_scripted_peer(tmp_path, monkeypatch, silent):
    server = _NativeServer((lambda server, frame: None) if silent else _click_with_tool)
    monkeypatch.setattr(sweep, "LEAD_IN_S", 0.2)
    monkeypatch.setattr(cli, "load_voice", lambda directory: (_voice(), {}))
    monkeypatch.setattr(paths.DuplexClient, "_default_connect", lambda self, url: server.connect(url))
    code = cli.main(
        [
            "sweep",
            "--model",
            "mock",
            "--output-dir",
            str(tmp_path),
            "--fps",
            "5",
            "--window-s",
            "1.1",
            "--timeout-s",
            "1",
            "--drain-s",
            "0.1",
        ]
    )
    result = json.loads((tmp_path / "sweep.json").read_text())
    assert len([r for r in result["trace"] if r["kind"] == "speech"]) == 1
    assert not any(m["type"] == "response.create" for m in server.sent)
    if silent:
        assert code == 1 and result["failure"] == "no correct initial click"
        assert result["summary"] is None
    else:
        assert code == 0 and result["failure"] is None
        assert result["summary"]["ordered_hits"] > 0
        assert result["summary"]["matched_receipts"] > 0


def test_sweep_arms_first_hit_after_partial_speech_send(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now

    async def sleep(delay):
        clock.now += delay

    monkeypatch.setattr(sweep, "time", clock)
    monkeypatch.setattr(paths, "time", clock)
    monkeypatch.setattr(sweep, "asyncio", SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(sweep, "LEAD_IN_S", 0.2)
    episode = sweep.SilentEpisode(3, 0.05, 1, 0)
    path = sweep.SweepPath(PathOptions(url="ws://test", model="mock", frame_mode="standalone"), episode, 5)
    samples = []

    async def append(pcm):
        samples.append(pcm)
        if len(samples) == 3:
            clock.now += 0.3
            path.world.click(episode.screen.centres[episode.first_colour], "tool", call_id="early")

    async def send(event):
        if episode.target and episode.start is None:
            path.world.click(episode.screen.centres[episode.first_colour], "tool", call_id="valid")

    path.client = SimpleNamespace(append_audio=append, send=send)
    asyncio.run(path._stream(_voice()))
    assert samples[1] + samples[2] == _voice()["first"][episode.first_colour] + bytes(3200)
    assert all(not any(chunk) for chunk in samples[3:])
    assert episode.start == pytest.approx(0.9)
    assert episode.opportunities[0].opened_at == pytest.approx(0.9)
    assert [row["outcome"] for row in path.world.trace if row["kind"] == "click"] == ["before_instruction", "hit"]


def test_sweep_rejected_input_is_not_a_success(monkeypatch, tmp_path):
    class RefuseAfterClick(_NativeServer):
        def handle(self, message):
            super().handle(message)
            if message.get("item", {}).get("type") == "function_call_output":
                self.emit("error", error={"code": "input_backpressure", "message": "pending input exceeded"})

    server = RefuseAfterClick(_click_with_tool)
    monkeypatch.setattr(sweep, "LEAD_IN_S", 0.2)
    args = cli._parser().parse_args(
        [
            "sweep",
            "--model",
            "mock",
            "--output-dir",
            str(tmp_path),
            "--fps",
            "5",
            "--window-s",
            "0.5",
            "--drain-s",
            "0.1",
        ]
    )
    result = asyncio.run(sweep.run_sweep(args, _voice(), connect=server.connect))
    assert result["window_start_s"] is not None
    assert result["summary"] is None
    assert "input_backpressure" in result["failure"] and "pending input exceeded" in result["failure"]


@pytest.mark.parametrize("pending", [0, 1, 3])
def test_first_hit_pending_frames_use_receipt_order(pending):
    episode = sweep.SilentEpisode(3, 2, 10, 2)
    world = World(episode)
    episode.speak(ends_at=0)

    def receipt(key, at, modality="vision"):
        world.note(
            "server_event",
            at,
            event={"type": "input_audio_buffer.unit_done", "modality": modality, "request_event_id": key},
        )

    world.note("frame_sent", 0.2, frame_id="ack", send_started_s=0.1, layout=0)
    world.note("click", 0.22, outcome="empty", layout=0)
    world.note("frame", 0.25, id="capture-only", layout=0)
    receipt("raced", 0.3)
    world.note("frame_sent", 0.32, frame_id="raced", send_started_s=0.29, layout=0)
    for i in range(pending):
        world.note("frame_sent", 0.5 + i * 0.2, frame_id=f"p{i}", send_started_s=0.48 + i * 0.2, layout=0)
    receipt("p0", 0.98, "audio")
    receipt("unknown", 0.99)
    receipt("ack", 1)
    receipt("ack", 1)
    world.note("click", 1, outcome="hit", layout=0)
    receipt("p0", 1)
    receipt("p1", 1.1)
    world.note("frame_sent", 1.2, frame_id="straddle", send_started_s=0.99, layout=1)
    world.note("frame_sent", 2, frame_id="in-window", send_started_s=1.99, layout=1)
    receipt("in-window", 2.1)
    snapshot = sweep.window_metrics(world, 1, 10, 2)
    assert snapshot["pending_frames_at_first_hit"] == pending
    if pending:
        assert snapshot["oldest_pending_frame_ms_at_first_hit"] == pytest.approx(520)
    else:
        assert snapshot["oldest_pending_frame_ms_at_first_hit"] is None
    assert snapshot["frames_sent"] == snapshot["matched_receipts"] == 1
    assert snapshot["unmatched"] == 0
