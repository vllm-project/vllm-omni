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

from benchmarks.duplex_computer_use import cli, paths, voice  # noqa: E402
from benchmarks.duplex_computer_use.baselines import simulate  # noqa: E402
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


def test_a_late_click_after_the_deadline_does_not_rescue_the_target(monkeypatch):
    episode = Episode(1, timeout_s=2.0, follow_ups=FOLLOW_UPS)
    world = World(episode)
    episode.speak(ends_at=0.0)
    target = episode.screen.centres[episode.first_colour]
    monkeypatch.setattr(paths, "time", SimpleNamespace(monotonic=lambda: 2.5))
    click = world.click(target, "planner")
    assert click["outcome"] == "stale_position"
    assert click["layout"] == episode.opportunities[1].layout == 1
    assert not episode.opportunities[0].hit
    click["unit_frame_layout"] = 0
    trial = cli._trial(1, world, None)
    assert aggregate([trial], follow_ups=FOLLOW_UPS)["clicks"]["made_on_an_older_layout"] == 1
    hit = world.click(episode.screen.centres[episode.first_colour], "planner")
    assert (hit["outcome"], hit["layout"], episode.screen.layout) == ("hit", 1, 2)


def test_late_tick_expires_all_elapsed_targets_and_waits_for_the_correction():
    episode = Episode(1, timeout_s=2.0, follow_ups=(2, 1))
    episode.speak(ends_at=1.0)
    episode.tick(5.5)
    assert [(t.opened_at, t.closed_at) for t in episode.opportunities] == [(1, 3), (3, 5), (5, None)]
    assert episode.screen.layout == 2
    episode.tick(20.0)
    assert episode.opportunities[-1].closed_at == 7.0
    assert episode.wants_speech == episode.second_colour


def test_simulation_advances_at_deadlines_between_clicks():
    world = World(Episode(9, timeout_s=10.0, follow_ups=FOLLOW_UPS))
    simulate("random", world, click_interval_s=6.0, seed=9)
    first, follow_up = world.episode.opportunities[:2]
    assert not first.hit and first.closed_at == first.deadline == follow_up.opened_at
    assert follow_up.hit and follow_up.closed_at - follow_up.opened_at == 2.0


def test_simulation_processes_multiple_timeouts_before_the_next_click():
    world = World(Episode(0, timeout_s=1.0, follow_ups=FOLLOW_UPS))
    simulate("oracle", world, click_interval_s=10.0, seed=0)
    assert not world.trace
    assert [(t.opened_at, t.closed_at) for t in world.episode.opportunities] == [(3, 4), (4, 5), (8, 9), (9, 10)]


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


@pytest.mark.parametrize("option", ["--timeout-s", "--click-interval-s"])
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "-inf"])
def test_run_rejects_invalid_timing_arguments(option, value, tmp_path):
    with pytest.raises(SystemExit) as error:
        cli._parser().parse_args(["run", "--path", "oracle", f"{option}={value}", "--output-dir", str(tmp_path)])
    assert error.value.code == 2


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


async def test_delayed_append_does_not_backdate_the_correction(monkeypatch):
    now = 0.0
    world = World(Episode(1, follow_ups=(0, 0)))
    session = paths.DuplexPath(PathOptions(url="ws://test", model="m"), world)

    async def sleep(delay):
        nonlocal now
        now += delay

    async def send_input(pcm, *, end_us, frame):
        nonlocal now
        episode = world.episode
        if end_us == 600_000:
            now += 0.5
            assert world.click(episode.screen.centres[episode.first_colour], "text")["outcome"] == "hit"
            now += 0.1
        elif end_us == 800_000:
            assert any(pcm)
            assert world.click(episode.screen.centres[episode.second_colour], "text")["outcome"] == "during_speech"
        elif end_us == 1_000_000:
            assert world.click(episode.screen.centres[episode.second_colour], "text")["outcome"] == "hit"

    monkeypatch.setattr(paths, "LEAD_IN_S", 0.0)
    monkeypatch.setattr(paths, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(paths.asyncio, "sleep", sleep)
    monkeypatch.setattr(session, "send_input", send_input)
    await session._stream(_voice())
    correction = next(row for row in world.trace if row.get("utterance") == "correction")
    assert correction["at_s"] == pytest.approx(1.2)
    assert correction["ends_at_s"] == pytest.approx(1.5)
    assert world.episode.opportunities[-1].closed_at == pytest.approx(1.6)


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
@pytest.mark.parametrize(("path", "act"), [("minicpmo", _click_in_text), ("sage", _click_in_delegate)])
def test_missing_receipt_does_not_assign_a_future_frame(path, act, frame_mode, monkeypatch):
    class MissingReceipt(_NativeServer):
        def emit(self, type_, **fields):
            if type_ == "input_audio_buffer.unit_done" and fields.get("audio_end_us") == 600_000:
                return
            super().emit(type_, **fields)

    world, summary = _play(path, MissingReceipt(act), monkeypatch, frame_mode=frame_mode)
    hits = [row for row in world.trace if row.get("outcome") == "hit"]
    assert [hit.get("unit_frame_layout") for hit in hits] == [None, 1, 2, 3]
    assert all(hit["unit_frame_age_s"] >= 0 for hit in hits[1:])
    assert summary["clicks"]["made_on_an_older_layout"] == 0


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


def _open_last_target(world):
    episode = world.episode
    episode.speak(ends_at=paths.time.monotonic())
    world.click(episode.screen.centres[episode.target], "test")
    world.click(episode.screen.centres[episode.target], "test")
    episode.speak(ends_at=paths.time.monotonic())


@pytest.mark.parametrize(
    ("path", "mode"),
    [
        ("native-tools", "paired"),
        ("native-tools", "standalone"),
        ("sage", "paired"),
        ("sage", "standalone"),
        ("qwen-vad", "paired"),
        ("sage-planner", "paired"),
    ],
)
async def test_no_frame_when_the_last_target_expires_at_capture(path, mode, monkeypatch):
    world = World(Episode(7, follow_ups=(1, 0)))
    _open_last_target(world)
    world.episode.opportunities[-1].deadline = 0
    options = PathOptions(url="ws://test", model="m", frame_mode=mode)
    if path == "sage-planner":
        planner = paths.SagePlannerPath(options, world, planner=object())
        await planner._plan("click")
        assert not any(row["kind"] == "planner_error" for row in world.trace)
    else:
        session = PATHS[path](options, world)

        async def audio(pcm, *, video_frames=None):
            assert not video_frames

        monkeypatch.setattr(session.client, "append_audio", audio)
        await session.send_input(bytes(6400), end_us=1_000_000, frame=True)
    assert world.episode.done and world.frames == 0
    assert not any(row["kind"] == "frame_sent" for row in world.trace)


async def test_qwen_speech_interrupts_an_upload_before_response_create(monkeypatch):
    path = paths.QwenVadPath(PathOptions(url="ws://test", model="m"), World(Episode(7)))
    uploading, release = asyncio.Event(), asyncio.Event()
    requests = []

    async def send(message):
        if message["type"] == "conversation.item.create":
            uploading.set()
            await release.wait()
        elif message["type"] == "response.create":
            requests.append(message)

    monkeypatch.setattr(path.client, "send", send)
    path._arm(0)
    interrupted = path._next
    try:
        await asyncio.wait_for(uploading.wait(), 2)
        await path.on_event(paths.DuplexEvent({"type": "input_audio_buffer.speech_started"}))
        release.set()
        await asyncio.sleep(0)
        assert not requests
        assert not path._requested
    finally:
        interrupted.cancel()
        await asyncio.gather(interrupted, return_exceptions=True)
        await path.stop()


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


@pytest.mark.parametrize("with_tool", [False, True])
def test_qwen_applies_only_published_clicks_in_a_text_reply(with_tool, monkeypatch):
    class OneReply(_TurnServer):
        def handle(self, message):
            if not self.responses:
                super().handle(message)

        def respond(self, *, text=None, call=None):
            assert self.colour is not None
            x, y = _find(list(self.images.values())[-1], self.colour)
            tool = ("click", {"x": x, "y": y}) if with_tool else None
            super().respond(text=f"I would click({x}, {y})", call=tool)

    world, summary = _play("qwen-vad", OneReply(), monkeypatch, timeout_s=0.3)
    assert summary["unusable_actions"] == 1
    assert summary["clicks"]["total"] == summary["kinds"][FIRST]["hits"] == int(with_tool)
    assert all(row["source"] == "tool" for row in world.trace if row["kind"] == "click")


@pytest.mark.parametrize("write_type", ["response.create", "function_call_output", "input_audio_buffer.append"])
def test_cancelled_qwen_request_fails_the_trial(write_type, tmp_path, monkeypatch):
    class CancelledWrite(_TurnServer):
        cancelled = False

        async def send(self, raw):
            message = json.loads(raw)
            kind = message["type"]
            if kind == "conversation.item.create":
                kind = message["item"]["type"]
            if not self.cancelled and kind == write_type:
                self.cancelled = True
                write = asyncio.get_running_loop().create_future()
                write.cancel()
                await write
            await super().send(raw)

    server = CancelledWrite()
    monkeypatch.setattr(cli, "_FOLLOW_UPS", FOLLOW_UPS)
    monkeypatch.setattr(cli, "load_voice", lambda _: (_voice(), {}))
    monkeypatch.setattr(paths, "LEAD_IN_S", 0.2)
    monkeypatch.setattr(paths.DuplexClient, "_default_connect", lambda self, url: server.connect(url))
    argv = ["run", "--path", "qwen-vad", "--model", "m", "--output-dir", str(tmp_path), "--trials", "1"]
    assert cli.main([*argv, "--seed", "7", "--warmup", "0", "--timeout-s", "2"]) == 1
    assert server.cancelled
    trial = json.loads((tmp_path / "trial-7.json").read_text())
    expected = "background operation was cancelled" if write_type == "response.create" else "CancelledError"
    assert expected in trial["failure"]
    assert json.loads((tmp_path / "result.json").read_text())["summary"]["failed_trials"] == 1


async def test_cancelling_the_run_propagates_to_the_caller(tmp_path, monkeypatch):
    started = asyncio.Event()

    async def blocked_append(self, pcm):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(cli, "load_voice", lambda _: (_voice(), {}))
    monkeypatch.setattr(paths.DuplexClient, "append_audio", blocked_append)
    argv = ["run", "--path", "qwen-vad", "--model", "m", "--output-dir", str(tmp_path), "--trials", "1"]
    args = cli._parser().parse_args([*argv, "--warmup", "0"])
    run = asyncio.create_task(cli.run_path(args, connect=_TurnServer().connect))
    try:
        await asyncio.wait_for(started.wait(), 2)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(run, 2)
    finally:
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
    assert not (tmp_path / "result.json").exists()


def test_qwen_fails_the_trial_when_server_vad_is_unavailable(tmp_path, monkeypatch):
    class NoVad(_ScriptedServer):
        def handle(self, message):
            if message["type"] == "input_audio_buffer.append" and not self.audio_us:
                self.hear(message)
                self.emit("error", error={"code": "server_vad_unavailable", "message": "missing VAD backend"})

    server = NoVad()
    monkeypatch.setattr(cli, "load_voice", lambda directory: (_voice(), {}))
    monkeypatch.setattr(paths, "LEAD_IN_S", 0.0)
    monkeypatch.setattr(paths.DuplexClient, "_default_connect", lambda self, url: server.connect(url))
    argv = ["run", "--path", "qwen-vad", "--model", "m", "--output-dir", str(tmp_path), "--trials", "1"]
    assert cli.main([*argv, "--warmup", "0", "--timeout-s", "0.05"]) == 1
    summary = json.loads((tmp_path / "result.json").read_text())["summary"]
    assert summary["failed_trials"] == summary["errors"] == 1
    trial = json.loads((tmp_path / "trial-0.json").read_text())
    assert "missing VAD backend" in trial["failure"]


@pytest.mark.parametrize(
    ("path", "error", "failure"),
    [
        ("sage", None, None),
        ("native-tools", None, None),
        ("qwen-vad", "server_vad_unavailable", "missing VAD backend"),
        ("qwen-vad", "marker", None),
        ("sage", "stalled", "TimeoutError"),
        ("native-tools", "send_failed", "broken reply"),
    ],
)
def test_shutdown_finishes_the_last_reply_and_checks_errors(path, error, failure, tmp_path, monkeypatch):
    server = _ScriptedServer()
    sending = asyncio.Event()
    replies = []

    async def stream(self, voice):
        _open_last_target(self.world)
        episode = self.world.episode
        x, y = episode.screen.centres[episode.target]
        args = {"x": x * 1000 / WIDTH, "y": y * 1000 / HEIGHT}
        if path == "sage":
            server.respond(call=("delegate", {"query": f"click({args['x']}, {args['y']})"}))
        else:
            server.respond(call=("click", args))
        await asyncio.wait_for(sending.wait(), 2)
        assert episode.done

    async def reply(self, call_id, result):
        sending.set()
        if error == "stalled":
            await asyncio.Event().wait()
        if path == "qwen-vad":
            server.emit("error", error={"code": error, "message": "missing VAD backend"})
        server.respond(call=("click", {"x": 0, "y": 0}))
        await asyncio.sleep(0.05)
        if error == "send_failed":
            raise ConnectionError("broken reply")
        replies.append((call_id, result))

    monkeypatch.setattr(cli, "_FOLLOW_UPS", (1, 0))
    monkeypatch.setattr(cli, "load_voice", lambda _: (_voice(), {}))
    monkeypatch.setattr(cli, "reference_audio_data_url", lambda _: None)
    monkeypatch.setattr(paths.DuplexClient, "_default_connect", lambda self, url: server.connect(url))
    monkeypatch.setattr(paths.DuplexClient, "send_function_call_output", reply)
    monkeypatch.setattr(paths.DuplexPath, "_stream", stream)
    if error == "server_vad_unavailable":
        monkeypatch.setattr("vllm_omni.clients.duplex._MAX_BUFFERED_EVENTS", 3)
    if error == "stalled":
        monkeypatch.setattr(paths, "_TOOL_REPLY_TIMEOUT_S", 0.1, raising=False)
    args = ["run", "--path", path, "--model", "m", "--output-dir", str(tmp_path), "--ref-audio", "mock"]
    assert cli.main([*args, "--trials", "1", "--warmup", "0"]) == int(failure is not None)
    trial = json.loads((tmp_path / "trial-0.json").read_text())
    summary = json.loads((tmp_path / "result.json").read_text())["summary"]
    assert summary["failed_trials"] == int(failure is not None)
    if failure:
        assert failure in trial["failure"]
    if path == "qwen-vad":
        assert summary["errors"] == 1
    assert [r["outcome"] for r in trial["trace"] if r["kind"] == "click"] == ["hit"] * 3
    assert replies == ([] if error in ("stalled", "send_failed") else [("cr1", "ok")])


@pytest.mark.parametrize("code", ["server_vad_unavailable", "marker"])
def test_qwen_records_close_error_once_without_extending_overlap(tmp_path, monkeypatch, code):
    class Transport(_ScriptedServer):
        async def send(self, raw):
            if json.loads(raw)["type"] == "session.close":
                self.emit("error", error={"code": code, "message": "close marker"})
            await super().send(raw)

    server = Transport()

    async def stream(self, voice):
        self.world.note("microphone_started")
        _open_last_target(self.world)
        episode = self.world.episode
        episode.tick(episode.opportunities[-1].deadline)
        assert episode.done

    monkeypatch.setattr(cli, "_FOLLOW_UPS", (1, 0))
    monkeypatch.setattr(cli, "load_voice", lambda _: (_voice(), {}))
    monkeypatch.setattr(paths.DuplexClient, "_default_connect", lambda self, url: server.connect(url))
    monkeypatch.setattr(paths.DuplexPath, "_stream", stream)
    args = ["run", "--path", "qwen-vad", "--model", "mock", "--output-dir", str(tmp_path)]
    fatal = code == "server_vad_unavailable"
    assert cli.main([*args, "--trials", "1", "--warmup", "0"]) == int(fatal)
    summary = json.loads((tmp_path / "result.json").read_text())["summary"]
    trace = json.loads((tmp_path / "trial-0.json").read_text())["trace"]
    assert summary["errors"] == 1 and summary["failed_trials"] == int(fatal)
    stops = [i for i, row in enumerate(trace) if row["kind"] == "session_stopping"]
    errors = [i for i, row in enumerate(trace) if row.get("event", {}).get("type") == "error"]
    assert len(stops) == len(errors) == 1 and stops[0] < errors[0]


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


def test_cancelled_write_preserves_completed_peer(tmp_path, monkeypatch):
    closed = asyncio.Event()

    class First(_NativeServer):
        async def close(self):
            await super().close()
            closed.set()

    class Second(_NativeServer):
        async def send(self, raw):
            if json.loads(raw)["type"] == "input_audio_buffer.append":
                await asyncio.wait_for(closed.wait(), 10)
                write = asyncio.get_running_loop().create_future()
                write.cancel()
                await write
            await super().send(raw)

    peers = iter([First(_click_with_tool), Second(_click_with_tool)])
    monkeypatch.setattr(paths.DuplexClient, "_default_connect", lambda self, url: next(peers).connect(url))
    monkeypatch.setattr(cli, "load_voice", lambda _: (_voice(), {}))
    monkeypatch.setattr(cli, "_FOLLOW_UPS", FOLLOW_UPS)
    monkeypatch.setattr(paths, "LEAD_IN_S", 0.2)
    args = ["run", "--path", "native-tools", "--model", "mock", "--output-dir", str(tmp_path)]
    assert cli.main([*args, "--trials", "2", "--concurrency", "2", "--warmup", "0"]) == 1
    summary = json.loads((tmp_path / "result.json").read_text())["summary"]
    assert summary["trials"] == 2 and summary["failed_trials"] == 1
    assert summary["clicks"]["outcomes"] == {"hit": 4}
    assert json.loads((tmp_path / "trial-0.json").read_text())["failure"] is None
    assert "CancelledError" in json.loads((tmp_path / "trial-1.json").read_text())["failure"]


@pytest.mark.parametrize("failed_slot", [0, 1])
def test_qwen_cancelled_write_isolated_across_waves(failed_slot, tmp_path, monkeypatch):
    closed = asyncio.Event()

    class Healthy(_TurnServer):
        async def close(self):
            await super().close()
            closed.set()

    class CancelledWrite(_TurnServer):
        cancelled = False

        async def send(self, raw):
            if not self.cancelled and json.loads(raw)["type"] == "response.create":
                await asyncio.wait_for(closed.wait(), 10)
                self.cancelled = True
                write = asyncio.get_running_loop().create_future()
                write.cancel()
                await write
            await super().send(raw)

    broken = CancelledWrite()
    peers = [Healthy(), _TurnServer(), _TurnServer()]
    peers.insert(failed_slot, broken)
    connections = iter(peers)
    monkeypatch.setattr(paths.DuplexClient, "_default_connect", lambda self, url: next(connections).connect(url))
    monkeypatch.setattr(cli, "load_voice", lambda _: (_voice(), {}))
    monkeypatch.setattr(cli, "_FOLLOW_UPS", FOLLOW_UPS)
    monkeypatch.setattr(paths, "LEAD_IN_S", 0.2)
    args = ["run", "--path", "qwen-vad", "--model", "mock", "--output-dir", str(tmp_path)]
    rc = cli.main([*args, "--seed", "7", "--trials", "4", "--concurrency", "2", "--warmup", "0", "--timeout-s", "2"])
    assert broken.cancelled
    summary = json.loads((tmp_path / "result.json").read_text())["summary"]
    assert summary["trials"] == 4 and summary["failed_trials"] == 1
    assert rc == 1
    for index, seed in enumerate(range(7, 11)):
        trial = json.loads((tmp_path / f"trial-{seed}.json").read_text())
        assert (trial["wave"], trial["slot"]) == divmod(index, 2)
        if index == failed_slot:
            assert "background operation was cancelled" in trial["failure"]
        else:
            assert trial["failure"] is None
            assert sum(target["hit"] for target in trial["opportunities"]) == 4


async def test_whole_run_cancellation_propagates(tmp_path, monkeypatch):
    started = asyncio.Event()

    async def run(self, voice):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(PATHS["native-tools"], "run", run)
    monkeypatch.setattr(cli, "load_voice", lambda _: (_voice(), {}))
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
            "2",
            "--concurrency",
            "2",
            "--warmup",
            "0",
        ]
    )
    task = asyncio.create_task(cli.run_path(args))
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize("mode", ["paired", "standalone"])
async def test_completed_arguments_before_capture_do_not_verify_a_hit(monkeypatch, mode):
    monkeypatch.setattr(paths, "LEAD_IN_S", 0.2)

    async def trial(early):
        world = World(Episode(7, follow_ups=FOLLOW_UPS))

        class Peer(_NativeServer):
            def handle(self, message):
                super().handle(message)
                if message.get("item", {}).get("call_id") != "cr1":
                    return
                x, y = world.episode.screen.centres[world.episode.target]
                args = json.dumps({"x": round(x * 1000 / WIDTH), "y": round(y * 1000 / HEIGHT)})
                item = {"type": "function_call", "call_id": "cr2", "name": "click", "arguments": args}
                if early == "arguments":
                    self.emit("response.function_call_arguments.done", call_id="cr2", arguments=args)
                elif early == "partial":
                    self.emit("response.function_call_arguments.delta", call_id="cr2", delta=args[:5])
                    self.emit("response.output_item.added", item={**item, "status": "in_progress"})
                else:
                    self.emit(early, item={**item, "status": "completed"})

        peer = Peer(_click_with_tool)
        path = PATHS["native-tools"](
            PathOptions(url="ws://test", model="m", frame_mode=mode), world, connect=peer.connect
        )
        await path.run(_voice())
        trace = world.trace
        arrivals = [
            i for i, row in enumerate(trace) if row["kind"] == "tool_call_received" and row["for_call_id"] == "cr2"
        ]
        frame = next(i for i, row in enumerate(trace) if row["kind"] == "frame_sent" and row["layout"] == 1)
        click = next(i for i, row in enumerate(trace) if row.get("call_id") == "cr2")
        assert len(arrivals) == 1 and frame < click
        assert (arrivals[0] < frame) == (early != "partial")
        return cli._trial(7, world, None)

    trials = await asyncio.gather(
        *(
            trial(kind)
            for kind in (
                "arguments",
                "conversation.item.added",
                "conversation.item.created",
                "response.output_item.added",
                "partial",
            )
        )
    )
    for i, trial_data in enumerate(trials):
        summary = aggregate([trial_data], follow_ups=FOLLOW_UPS, tool_trace="ordered")
        assert summary["clicks"]["outcomes"] == {"hit": 4}
        assert summary["tool_trace"]["calls"] == summary["tool_trace"]["results_sent"] == 4
        assert summary["tool_trace"]["verified_silent_hits"] == (2 if i == 4 else 1)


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
    captured = world.capture("camera")
    assert captured is not None
    _, initial = captured

    async def click(call_id, point):
        world.note("tool_call_received", for_call_id=call_id)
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


@pytest.mark.parametrize("mode", ["paired", "standalone"])
def test_silent_hits_use_dispatch_order_across_concurrent_subscribers(monkeypatch, mode):
    monkeypatch.setattr(paths, "LEAD_IN_S", 0.2)

    async def trial(yields):
        class Transport(_NativeServer):
            async def send(self, raw):
                await super().send(raw)
                if json.loads(raw).get("video_frames"):
                    for _ in range(yields):
                        await asyncio.sleep(0)

        server = Transport(_click_with_tool)
        world = World(Episode(7, timeout_s=3, follow_ups=FOLLOW_UPS))
        options = PathOptions(url="ws://test", model="mock", frame_mode=mode)
        await PATHS["native-tools"](options, world, connect=server.connect).run(_voice())
        return cli._trial(7, world, None)

    async def play():
        return await asyncio.gather(*(trial(n) for n in range(3)))

    trials = asyncio.run(play())
    for yields, trial_data in enumerate(trials):
        trace = trial_data["trace"]
        arrivals = [i for i, row in enumerate(trace) if row["kind"] == "tool_call_received"]
        frames = [i for i, row in enumerate(trace) if row["kind"] == "frame_sent"]
        assert len(frames) == len(arrivals) == 4
        assert all((arrival < frame) == bool(yields) for arrival, frame in zip(arrivals, frames, strict=True))
        summary = aggregate([trial_data], follow_ups=FOLLOW_UPS, tool_trace="ordered")
        assert summary["clicks"]["outcomes"] == {"hit": 4}
        assert summary["tool_trace"]["results_sent"] == 4
        assert summary["tool_trace"]["verified_silent_hits"] == (0 if yields else 2)
    combined = aggregate(trials, follow_ups=FOLLOW_UPS, tool_trace="ordered")
    assert combined["tool_trace"]["verified_silent_hits"] == 2
    trials[0]["trace"] = [row for row in trials[0]["trace"] if row["kind"] != "tool_call_received"]
    assert aggregate(trials, follow_ups=FOLLOW_UPS, tool_trace="ordered")["tool_trace"]["verified_silent_hits"] == 0


@pytest.mark.parametrize("delay", [0.0, 0.45])
def test_queued_events_remain_visible_without_an_extra_click(monkeypatch, delay):
    class Transport(_NativeServer):
        async def send(self, raw):
            message = json.loads(raw)
            if message.get("item", {}).get("call_id") == "cr4":
                await asyncio.sleep(delay)
            await super().send(raw)
            if message.get("video_frames") and self.responses == 4:
                self.emit("error", error={"type": "invalid_request_error", "code": "marker", "message": "test"})
                self.respond(call=("click", {"x": 0, "y": 0}))

    monkeypatch.setattr(paths, "LEAD_IN_S", 0.2)
    server = Transport(_click_with_tool)
    world = World(Episode(7, timeout_s=3, follow_ups=FOLLOW_UPS))
    options = PathOptions(url="ws://test", model="mock")
    path = PATHS["native-tools"](options, world, connect=server.connect)
    asyncio.run(path.run(_voice()))
    summary = aggregate([cli._trial(7, world, None)], follow_ups=FOLLOW_UPS, tool_trace=path.tool_trace)
    arrivals = [row["for_call_id"] for row in world.trace if row["kind"] == "tool_call_received"]
    replies = [msg["item"]["call_id"] for msg in server.sent if msg["type"] == "conversation.item.create"]
    assert arrivals == ["cr1", "cr2", "cr3", "cr4", "cr5"]
    assert replies == arrivals[:4]
    assert summary["errors"] == 1
    assert summary["clicks"]["outcomes"] == {"hit": 4}
    assert summary["tool_trace"] == {"calls": 4, "results_sent": 4, "rejected": 0, "verified_silent_hits": 2}
    assert not any(row.get("outcome") == "after_end" for row in world.trace)


def _last_tool_click():
    world = World(Episode(3, follow_ups=(0, 0)))
    episode = world.episode
    episode.speak(ends_at=paths.time.monotonic())
    world.click(episode.screen.centres[episode.target], "tool", call_id="first")
    episode.speak(ends_at=paths.time.monotonic())
    x, y = episode.screen.centres[episode.target]
    return world, {"x": x * 1000 / WIDTH, "y": y * 1000 / HEIGHT}


@pytest.mark.parametrize("mode", ["paired", "standalone"])
@pytest.mark.parametrize("during_audio", [False, True])
def test_final_hit_does_not_send_another_frame(monkeypatch, mode, during_audio):
    world, args = _last_tool_click()
    options = PathOptions(url="ws://test", model="mock", frame_mode=mode, frame_interval_ms=200)
    path = PATHS["native-tools"](options, world)
    replies = []

    async def finish():
        await path._on_click_call({"name": "click", "call_id": "last", "arguments": args})

    async def wake(delay):
        if not during_audio:
            await finish()

    async def reply(call_id, result):
        replies.append((call_id, result))

    async def append(pcm, *, video_frames=None):
        assert during_audio and not world.episode.done
        if mode == "paired":
            assert video_frames
        await finish()

    monkeypatch.setattr(paths, "asyncio", SimpleNamespace(sleep=wake))
    path.client = SimpleNamespace(send_function_call_output=reply, append_audio=append)
    asyncio.run(path._stream({}))
    assert world.episode.done and replies == [("last", "ok")]
    assert world.frames == int(during_audio and mode == "paired")
    assert world.capture("camera") is None
    last = next(row for row in world.trace if row.get("call_id") == "last")
    assert "first_frame_id" not in last and "first_frame_at_s" not in last


def test_qwen_final_hit_stops_both_camera_and_reprompt():
    world, args = _last_tool_click()
    path = PATHS["qwen-vad"](PathOptions(url="ws://test", model="mock"), world)
    replies = []

    async def reply(call_id, result):
        replies.append((call_id, result))

    async def append(pcm):
        await path._on_click_call({"name": "click", "call_id": "last", "arguments": args})

    async def play():
        await path.send_input(bytes(6400), end_us=1_000_000, frame=True)
        await path._continue(0)

    path.client = SimpleNamespace(append_audio=append, send_function_call_output=reply)
    asyncio.run(play())
    assert world.episode.done and replies == [("last", "ok")]
    assert world.frames == 0


@pytest.mark.parametrize(
    ("expiry", "expected"),
    [
        ("during", ["conversation.item.create"]),
        ("none", ["conversation.item.create", "response.create"]),
    ],
)
def test_qwen_rechecks_the_last_target_after_sending_the_image(expiry, expected):
    world, _ = _last_tool_click()
    path = PATHS["qwen-vad"](PathOptions(url="ws://test", model="mock", reprompt_s=0), world)
    target = world.episode.opportunities[-1]
    sent = []

    async def send(message):
        sent.append(message["type"])
        if message["type"] == "response.create":
            await path.on_event(paths.DuplexEvent({"type": "response.created"}))
        if expiry == "during":
            await asyncio.sleep(0)
            world.episode.tick(target.deadline)

    path.client = SimpleNamespace(send=send)
    asyncio.run(path._continue(0))
    assert sent == expected
    assert world.frames == 1


@pytest.mark.parametrize("outcome", ["sent", "failed", "timeout"])
def test_stream_end_waits_for_the_final_tool_result(monkeypatch, outcome):
    world, args = _last_tool_click()
    server = _NativeServer(_click_with_tool)
    path = PATHS["native-tools"](PathOptions(url="ws://test", model="mock"), world, connect=server.connect)
    sending = asyncio.Event()

    async def stream(voice):
        server.respond(call=("click", args))
        await sending.wait()

    async def reply(call_id, result):
        assert (call_id, result) == ("cr1", "ok")
        sending.set()
        if outcome == "timeout":
            await asyncio.Event().wait()
        await asyncio.sleep(0.01)
        if outcome == "failed":
            raise ConnectionError("final result failed")

    monkeypatch.setattr(path, "_stream", stream)
    monkeypatch.setattr(path.client, "send_function_call_output", reply)
    if outcome == "timeout":
        monkeypatch.setattr(paths, "_TOOL_REPLY_TIMEOUT_S", 0.05)
        with pytest.raises(TimeoutError):
            asyncio.run(path.run({}))
    elif outcome == "failed":
        with pytest.raises(ConnectionError, match="final result failed"):
            asyncio.run(path.run({}))
    else:
        asyncio.run(path.run({}))
    assert world.episode.done
    kinds = [row["kind"] for row in world.trace]
    assert kinds.count("tool_result_sent") == int(outcome == "sent")
    if outcome == "sent":
        assert kinds.index("tool_result_sent") < kinds.index("session_stopping")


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
        world.note("tool_call_received", for_call_id=call_id)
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
