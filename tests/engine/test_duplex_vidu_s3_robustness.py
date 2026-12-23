# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""What must hold for a Vidu S3 duplex session whatever the client, the timing or the stage does.

The session and the stage are both real here (see ``vidu_s3_closed_loop``), so
these tests cover what the two halves assume about each other. A failing random
test prints its seed and the operations that led to it.
"""

from __future__ import annotations

import asyncio
import os
import random
import struct
from collections import deque
from collections.abc import Awaitable, Callable

import numpy as np
import pytest

from tests.engine.vidu_s3_closed_loop import UNIT_SAMPLES, UNUSABLE, Client, ClosedLoop, StageClient, broken_png, png
from vllm_omni.engine.duplex import commands

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

TASKS = ("avatar", "editing")
#: A reset before the rollout opens and a cancel before its first chunk are refused; both depend on the timing.
TIMING_ERRORS = ("kv_reset_unavailable", "response_not_active")
#: Set ``VIDU_S3_FUZZ_SEEDS`` for a longer search.
NUM_SEEDS = int(os.environ.get("VIDU_S3_FUZZ_SEEDS", "12"))


# --------------------------------------------------------------------------- #
# What the client can check                                                   #
# --------------------------------------------------------------------------- #


def rendered_inputs(client: Client, stage: StageClient) -> list[list[int]]:
    """The input numbers behind every rendered unit, in order, without padding."""
    if client.loop.task == "editing":
        # A flush repeats the last frame.
        return [list(dict.fromkeys(frames)) for _, frames in stage.sources]
    units = []
    for delta in client.deltas:
        wave = client.loop.wave_of(delta)
        if delta["video"]["frame_stop"] - delta["video"]["frame_start"] == 13:
            assert not wave[:2000].any()  # the head frame is silent
            wave = wave[2000:]
        units.append(wave[wave > 0].tolist())
    return units


def assert_inputs_rendered_once_in_order(client: Client, stage: StageClient) -> None:
    """No input is lost, repeated or reordered, except what a cancel or clear dropped."""
    unit_size = UNIT_SAMPLES if client.loop.task == "avatar" else 4
    expected = client.first_input + 1
    for unit in rendered_inputs(client, stage):
        assert unit == list(range(unit[0], unit[0] + len(unit)))
        if unit[0] != expected:
            assert unit[0] > expected, f"input {unit[0]} was rendered twice"
            before = unit[0] - 1
            assert any(cut - kept <= before <= cut for cut, kept in client.cuts), (
                f"inputs {expected} to {before} were lost; cuts {client.cuts}"
            )
        expected = unit[-1] + 1
    dropped = max((cut for cut, _ in client.cuts), default=0)
    assert client.position - max(expected - 1, dropped) < unit_size


def assert_timeline(client: Client) -> None:
    """Chunks of one epoch follow each other without a gap, and audio and video have the same length."""
    ends: dict[int, tuple[int, int]] = {}
    epochs = []
    for delta in client.deltas:
        video = delta["video"]
        epoch = delta["metadata"]["epoch"]
        epochs.append(epoch)
        frames, samples = ends.get(epoch, (0, 0))
        assert (video["frame_start"], video["audio_start_sample"]) == (frames, samples)
        assert len(video["frames"]) == video["frame_stop"] - video["frame_start"]
        assert len(client.loop.wave_of(delta)) == 2000 * len(video["frames"])
        ends[epoch] = (video["frame_stop"], video["audio_stop_sample"])
    assert epochs == sorted(epochs), "a cancelled epoch rendered after its successor"


def assert_one_outcome_per_update(client: Client) -> None:
    revisions = [outcome["revision"] for outcome in client.outcomes]
    assert len(revisions) == len(set(revisions)), client.outcomes


def assert_one_acknowledgement_per_input(client: Client) -> None:
    indexes = [event["input_index"] for event in client.of_type("input_audio_buffer.processed")]
    assert indexes == list(range(1, client.appends + 1))


def assert_transcript(client: Client, stage: StageClient) -> None:
    assert_timeline(client)
    assert_inputs_rendered_once_in_order(client, stage)
    assert_one_outcome_per_update(client)
    assert_one_acknowledgement_per_input(client)


async def assert_still_works(client: Client, stage: StageClient) -> None:
    """The session renders new input to the end."""
    before = len(client.deltas)
    await client.media(2)
    await client.loop.run()
    await client.collect()
    assert client.alive
    assert len(client.deltas) >= before + 2
    assert_transcript(client, stage)


# --------------------------------------------------------------------------- #
# Random sessions                                                             #
# --------------------------------------------------------------------------- #


class RandomUser:
    """Send random valid and broken input, and remember what should come of it."""

    def __init__(self, client: Client, stage: StageClient, rng: random.Random, *, first_condition: int) -> None:
        self.client = client
        self.stage = stage
        self.rng = rng
        self.last_condition = first_condition
        self.prompt = self.image = first_condition
        self.expected_errors: list[str] = []
        self.updates = 0
        self.resets = 0
        #: Half of the sessions never cancel: every update they send has to be answered.
        self.cancels = rng.random() < 0.5
        self.log: list[str] = []

    async def act(self) -> None:
        action = self.rng.choices(
            [self.media, self.new_prompt, self.new_image, self.reset, self.broken, self.clear, self.cancel],
            weights=[50, 12, 12, 8, 6, 3, 3 if self.cancels else 0],
        )[0]
        self.log.append(action.__name__)
        await action()

    def _next_condition(self) -> int:
        self.last_condition += 1
        return self.last_condition

    async def media(self) -> None:
        if self.client.loop.task == "avatar":
            await self.client.speech(self.rng.choice([1, 960, 12000, 24000, 25000, 60000]))
        else:
            await self.client.camera(self.rng.randint(1, 9))

    async def new_prompt(self) -> None:
        self.updates += 1
        self.prompt = self._next_condition()
        await self.client.prompt(self.prompt)

    async def new_image(self) -> None:
        self.updates += 1
        self.image = self._next_condition()
        await self.client.image(self.image)

    async def reset(self) -> None:
        self.resets += 1
        await self.client.send(commands.ResetKV())

    async def broken(self) -> None:
        if self.rng.random() < 0.5:
            self.expected_errors.append("invalid_image")
            await self.client.image(data=broken_png())
        else:
            self.expected_errors.append("bad_event")
            self.client.appends += 1
            if self.client.loop.task == "avatar":
                await self.client.send(_speech_of([float("nan")] * 960))
            else:
                await self.client.send(commands.AppendAudio(video_frames=(broken_png(),), format="pcm_f32le"))

    async def clear(self) -> None:
        await self.client.clear()

    async def cancel(self) -> None:
        await self.client.cancel()


async def drive(loop: ClosedLoop, users: list[RandomUser], rng: random.Random, *, steps: int, failures: bool) -> None:
    """Interleave the users, the encoder threads and the stages in a random order."""
    for _ in range(steps):
        await rng.choice(users).act()
        await loop.yield_to_session(rng.choice([0, 0, 1, 3, 10]))
        if rng.random() < 0.3:
            await loop.settle()
        for replica, stage in enumerate(loop.stages):
            if rng.random() < 0.3:
                stage.encoder.finish(fail=failures and rng.random() < 0.3)
            for _ in range(rng.choice([0, 1, 1, 2, 5])):
                await loop.tick(replica, interactions=rng.choice([0, 1, 1, 4]))
        for user in users:
            await user.client.collect()


async def assert_converged(user: RandomUser) -> None:
    """Once everything settled, the model renders with what the client asked for last."""
    client, stage = user.client, user.stage
    assert client.alive, client.events[-3:]
    await client.media(3)
    await client.loop.run()
    await client.media(3)
    await client.loop.run()
    await client.collect()
    assert client.alive, client.events[-3:]
    assert_transcript(client, stage)
    errors = [code for code in client.error_codes if code not in TIMING_ERRORS]
    assert errors == user.expected_errors
    if not user.cancels:
        assert_every_update_is_answered(user)
    prompt_failed = user.prompt in stage.encoder.failed
    if not prompt_failed:
        assert stage.prompt == user.prompt
    if client.loop.task == "avatar" or not prompt_failed:
        # An Editing update is one replacement: it fails as a whole.
        assert stage.images == [user.image]


def assert_every_update_is_answered(user: RandomUser) -> None:
    accepted = user.resets - user.client.error_codes.count("kv_reset_unavailable")
    resets = [outcome for outcome in user.client.outcomes if outcome["type"] == "kv.reset"]
    if user.client.loop.task == "avatar":
        assert len(resets) == accepted
        assert len(user.client.outcomes) - len(resets) == user.updates
    else:
        # Resets that wait for the same camera frame are one reset, and so are updates that replace each other.
        assert bool(resets) == bool(accepted)


@pytest.mark.asyncio
@pytest.mark.parametrize("failures", [False, True], ids=["healthy", "encoder_failures"])
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("seed", range(NUM_SEEDS))
async def test_random_sessions_keep_their_promises(tmp_path, monkeypatch, task, seed, failures) -> None:
    rng = random.Random(f"{task}-{seed}-{failures}")
    loop = ClosedLoop(tmp_path, monkeypatch, task)
    client = await loop.open()
    user = RandomUser(client, loop.stages[0], rng, first_condition=1)
    try:
        await drive(loop, [user], rng, steps=60, failures=failures)
        await assert_converged(user)
        await client.send(commands.CloseSession())
        await loop.run()
        await client.collect()
        assert not client.alive and client.events[-1]["type"] == "session.closed"
        loop.assert_nothing_left()
    except BaseException:
        print(f"seed {seed}: {' '.join(user.log)}")
        raise
    finally:
        await loop.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("seed", range(max(1, NUM_SEEDS // 3)))
async def test_random_sessions_on_two_replicas_do_not_mix(tmp_path, monkeypatch, task, seed) -> None:
    rng = random.Random(f"two-{task}-{seed}")
    loop = ClosedLoop(tmp_path, monkeypatch, task, replicas=2)
    first = await loop.open("first", prompt=1, image=1)
    second = await loop.open("second", prompt=10001, image=10001, first_input=20000)
    await loop.settle()
    replicas = [loop.replica_of(client) for client in (first, second)]
    assert sorted(replicas) == [0, 1]
    users = [
        RandomUser(first, loop.stages[replicas[0]], rng, first_condition=1),
        RandomUser(second, loop.stages[replicas[1]], rng, first_condition=10001),
    ]
    try:
        await drive(loop, users, rng, steps=80, failures=True)
        for user in users:
            await assert_converged(user)
        # One session going away does not disturb the other.
        await loop.close(first)
        await loop.run()
        assert not first.alive
        await assert_still_works(second, users[1].stage)
        await loop.close(second)
        await loop.run()
        loop.assert_nothing_left()
    except BaseException:
        print(f"seed {seed}: {[' '.join(user.log) for user in users]}")
        raise
    finally:
        await loop.shutdown()


# --------------------------------------------------------------------------- #
# Ending a rollout at every point of its life                                 #
# --------------------------------------------------------------------------- #


Step = Callable[[ClosedLoop, Client], Awaitable[object]]


async def _finish_encoding(loop: ClosedLoop, client: Client) -> None:
    del client
    loop.stages[0].encoder.finish()


#: One session in small steps: opening, rendering, a prompt and an image on the way, a reset, a backlog.
SCRIPT: list[Step] = [
    lambda loop, client: client.media(1),
    lambda loop, client: loop.tick(),
    lambda loop, client: client.media(1),
    lambda loop, client: loop.tick(),
    lambda loop, client: client.prompt(2),
    lambda loop, client: loop.tick(),
    lambda loop, client: client.media(1),
    lambda loop, client: client.image(3),
    lambda loop, client: loop.tick(interactions=2),
    _finish_encoding,
    lambda loop, client: loop.tick(),
    lambda loop, client: client.send(commands.ResetKV()),
    lambda loop, client: client.media(3),
    lambda loop, client: loop.tick(),
    _finish_encoding,
    lambda loop, client: loop.tick(interactions=3),
]


async def _play(loop: ClosedLoop, client: Client, steps: int, *, settle: bool) -> None:
    for step in SCRIPT[:steps]:
        await step(loop, client)
        if settle:
            await loop.settle()


@pytest.mark.asyncio
@pytest.mark.parametrize("settle", [True, False], ids=["settled", "racing"])
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("steps", range(len(SCRIPT) + 1))
async def test_closing_at_any_point_leaves_nothing(tmp_path, monkeypatch, task, steps, settle) -> None:
    loop = ClosedLoop(tmp_path, monkeypatch, task)
    client = await loop.open()
    await _play(loop, client, steps, settle=settle)
    await client.send(commands.CloseSession())
    await loop.run()
    await client.collect()
    assert not client.alive and not client.error_codes
    assert client.events[-1]["type"] == "session.closed"
    assert_timeline(client)
    if task == "avatar":
        # An Avatar session speaks everything it was given before it closes.
        assert_inputs_rendered_once_in_order(client, loop.stages[0])
    loop.assert_nothing_left()

    # The replica is free for the next session.
    successor = await loop.open("successor", first_input=client.position)
    loop.stages[0].sources.clear()
    await assert_still_works(successor, loop.stages[0])
    await loop.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("command", [commands.CancelResponse(), commands.CancelInput()], ids=["response", "input"])
@pytest.mark.parametrize("settle", [True, False], ids=["settled", "racing"])
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("steps", range(len(SCRIPT) + 1))
async def test_cancelling_at_any_point_starts_a_clean_rollout(
    tmp_path, monkeypatch, task, steps, settle, command
) -> None:
    loop = ClosedLoop(tmp_path, monkeypatch, task)
    client = await loop.open()
    await _play(loop, client, steps, settle=settle)
    await client.cancel(command)
    await assert_still_works(client, loop.stages[0])
    # The new rollout opens with the latest prompt and image.
    assert loop.stages[0].prompt == (2 if steps >= 5 else 1)
    assert loop.stages[0].images == ([3] if steps >= 8 else [1])
    # A response exists from its first chunk on; before that only ``input.cancel`` stops the rollout.
    if client.error_codes:
        assert isinstance(command, commands.CancelResponse) and client.error_codes == ["response_not_active"]
    else:
        assert client.deltas[-1]["metadata"]["epoch"] == 1
    await loop.close(client)
    await loop.run()
    loop.assert_nothing_left()
    await loop.shutdown()


# --------------------------------------------------------------------------- #
# Input the session must refuse                                               #
# --------------------------------------------------------------------------- #


def _speech_of(values: list[float], *, rate: int = 48000, audio_format: str = "pcm_f32le") -> commands.AppendAudio:
    audio = struct.pack(f"<{len(values)}f", *values)
    return commands.AppendAudio(audio=audio, format=audio_format, sample_rate_hz=rate, is_speech=True)


def _image_message(url: object, *, role: str = "user") -> commands.CreateItem:
    content = [{"type": "input_image", "image_url": url}]
    return commands.CreateItem(item={"id": "bad", "type": "message", "role": role, "content": content})


def _data_url(data: str, media_type: str = "image/png") -> str:
    return f"data:{media_type};base64,{data}"


BAD_APPENDS = {
    "wrong_rate": _speech_of([0.1] * 16000, rate=16000),
    "wrong_format": commands.AppendAudio(audio=b"\0\0" * 24000, format="pcm16", sample_rate_hz=48000),
    "half_a_sample": commands.AppendAudio(audio=b"\0" * 95999, format="pcm_f32le", sample_rate_hz=48000),
    "nan": _speech_of([float("nan")] * UNIT_SAMPLES),
    "infinity": _speech_of([float("inf")] * UNIT_SAMPLES),
    "one_nan": _speech_of([0.1] * (UNIT_SAMPLES - 1) + [float("nan")]),
    "not_base64": commands.AppendAudio(video_frames=("%%%",), format="pcm_f32le"),
    "not_an_image": commands.AppendAudio(video_frames=("aGVsbG8=",), format="pcm_f32le"),
    "truncated_frame": commands.AppendAudio(video_frames=(broken_png(),), format="pcm_f32le"),
    "one_bad_frame_of_four": commands.AppendAudio(
        video_frames=(png(1), png(2), broken_png(), png(4)), format="pcm_f32le"
    ),
    "empty_frame": commands.AppendAudio(video_frames=("",), format="pcm_f32le"),
}

BAD_CONDITIONS = {
    "empty_prompt": commands.UpdateSession(patch={"instructions": ""}),
    "blank_prompt": commands.UpdateSession(patch={"instructions": " \n "}),
    "no_prompt": commands.UpdateSession(patch={"instructions": None}),
    "wall_clock": commands.UpdateSession(patch={"extra_body": {"clock": "wall"}}),
    "speed": commands.UpdateSession(patch={"audio": {"output": {"speed": 2.0}}}),
    "truncated_image": _image_message(_data_url(broken_png())),
    "image_that_is_text": _image_message(_data_url("aGVsbG8=")),
    "image_not_base64": _image_message(_data_url("%%%")),
    "remote_image": _image_message("https://example.com/image.png"),
    "no_image_url": _image_message(None),
    "assistant_image": _image_message(_data_url(png(9)), role="assistant"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("name", [*BAD_APPENDS, *BAD_CONDITIONS])
async def test_bad_input_is_refused_and_costs_nothing_else(tmp_path, monkeypatch, task, name) -> None:
    loop = ClosedLoop(tmp_path, monkeypatch, task)
    client = await loop.open()
    await client.media(2)
    await loop.run()
    # Half a unit waits in the buffer: the refused input must not mix with it.
    await (client.speech(1000) if task == "avatar" else client.camera(2))
    await client.collect()

    if name in BAD_APPENDS:
        client.appends += 1
        await client.send(BAD_APPENDS[name])
    else:
        await client.send(BAD_CONDITIONS[name])
    await loop.run()
    await client.collect()
    assert len(client.error_codes) == 1, client.error_codes
    await assert_still_works(client, loop.stages[0])
    assert (loop.stages[0].prompt, loop.stages[0].images) == (1, [1])
    assert len(client.error_codes) == 1
    # Nor does it come back with the next rollout.
    await client.cancel()
    await assert_still_works(client, loop.stages[0])
    assert (loop.stages[0].prompt, loop.stages[0].images) == (1, [1])
    await loop.close(client)
    await loop.run()
    loop.assert_nothing_left()
    await loop.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("task", TASKS)
async def test_an_image_the_model_cannot_use_leaves_the_last_good_one(tmp_path, monkeypatch, task) -> None:
    loop = ClosedLoop(tmp_path, monkeypatch, task)
    stage = loop.stages[0]
    client = await loop.open()
    await client.media(2)
    await loop.run()
    await client.image(5)
    await loop.run()
    await client.image(UNUSABLE)
    await loop.run()
    await assert_still_works(client, stage)
    assert client.outcomes[-1]["reason"] == "reference_encoding_failed"
    assert stage.images == [5]
    await client.prompt(2)
    await loop.run()
    await assert_still_works(client, stage)
    assert (stage.prompt, stage.images) == (2, [5])
    await client.cancel()
    await assert_still_works(client, stage)
    assert (stage.prompt, stage.images) == (2, [5])
    await client.image(6)
    await loop.run()
    await assert_still_works(client, stage)
    assert stage.images == [6] and not client.error_codes
    await loop.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("reset_first", [True, False])
async def test_an_editing_switch_and_a_reset_can_share_a_frame(tmp_path, monkeypatch, reset_first) -> None:
    loop = ClosedLoop(tmp_path, monkeypatch, "editing")
    client = await loop.open()
    await client.camera(5)  # nothing stays in the buffer: both wait for the next frame
    await loop.run()
    if reset_first:
        await client.send(commands.ResetKV())
    await client.image(5)
    await loop.run()
    if not reset_first:
        await client.send(commands.ResetKV())
    await assert_still_works(client, loop.stages[0])
    assert sorted(outcome["type"] for outcome in client.outcomes) == ["editing.switched", "kv.reset"]
    assert len({outcome["chunk_seq"] for outcome in client.outcomes}) == 1
    assert loop.stages[0].images == [5] and not client.error_codes
    await loop.shutdown()


# --------------------------------------------------------------------------- #
# A stage that fails                                                          #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["fail_next_step", "refuse_interactions"])
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("backlog", [1, 5])
async def test_a_stage_failure_ends_only_its_own_session(tmp_path, monkeypatch, task, fault, backlog) -> None:
    loop = ClosedLoop(tmp_path, monkeypatch, task, replicas=2)
    victim = await loop.open("victim")
    bystander = await loop.open("bystander", first_input=20000)
    await victim.media(2)
    await bystander.media(2)
    await loop.run()
    broken, healthy = (loop.stages[loop.replica_of(client)] for client in (victim, bystander))

    await victim.media(backlog)
    await loop.settle()
    setattr(broken, fault, True)
    await loop.run()
    await victim.collect()
    assert not victim.alive
    # The client learns why before the session is gone.
    kinds = [event["type"] for event in victim.events]
    assert "error" in kinds or victim.events[-1].get("reason"), kinds[-5:]
    aborted = [request_id for call in broken.abort_calls for request_id in call]
    assert len(aborted) == len(set(aborted))

    await assert_still_works(bystander, healthy)
    setattr(broken, fault, False)
    successor = await loop.open("successor", first_input=40000)
    broken.sources.clear()
    await assert_still_works(successor, broken)
    for client in (bystander, successor):
        await loop.close(client)
    await loop.run()
    loop.assert_nothing_left()
    await loop.shutdown()


# --------------------------------------------------------------------------- #
# Long sessions                                                               #
# --------------------------------------------------------------------------- #


def container_sizes(root: object, *, skip: tuple[type, ...]) -> dict[str, int]:
    """The size of every container reachable from ``root``, by attribute path."""
    sizes: dict[str, int] = {}
    seen: set[int] = set()
    queue = deque([("", root)])
    while queue:
        path, value = queue.popleft()
        if id(value) in seen or isinstance(value, (*skip, str, bytes, int, float, type(None), type, np.ndarray)):
            continue
        seen.add(id(value))
        if isinstance(value, dict | list | tuple | set | deque):
            sizes[path] = max(sizes.get(path, 0), len(value))
            children = value.values() if isinstance(value, dict) else value
            queue.extend((f"{path}[]", child) for child in children)
            continue
        if not type(value).__module__.startswith("vllm_omni"):
            continue
        names = set(getattr(value, "__dict__", ()))
        for cls in type(value).__mro__:
            slots = getattr(cls, "__slots__", ())
            names.update([slots] if isinstance(slots, str) else slots)
        queue.extend((f"{path}.{name}", getattr(value, name)) for name in names if hasattr(value, name))
    return sizes


@pytest.mark.asyncio
@pytest.mark.parametrize("task", TASKS)
async def test_a_long_session_does_not_grow(tmp_path, monkeypatch, task) -> None:
    loop = ClosedLoop(tmp_path, monkeypatch, task)
    stage = loop.stages[0]
    client = await loop.open()

    async def play(rounds: range) -> dict[str, int]:
        for number in rounds:
            await client.media(3)
            await client.prompt(number)
            await loop.run()
            await client.send(commands.ResetKV())
            await client.media(1)
            await loop.run()
            await client.collect()
        sizes = container_sizes(client.runner, skip=(StageClient, asyncio.Queue))
        sizes["free KV pages"] = -stage.stage.free_pages
        state = next(iter(stage.stage.runner.state_cache.values()))
        for name, value in container_sizes(state, skip=()).items():
            sizes[f"stage{name}"] = value
        return sizes

    early = await play(range(2, 22))
    late = await play(range(22, 82))
    assert not client.runner.session.assistant_audio_text_marks
    grown = {path: (early.get(path, 0), size) for path, size in late.items() if size > early.get(path, 0) + 8}
    assert not grown, grown
    assert_transcript(client, stage)
    assert stage.prompt == 81
    await loop.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("change_portrait", [False, True])
async def test_a_failed_avatar_prompt_can_be_sent_again(tmp_path, monkeypatch, change_portrait) -> None:
    loop = ClosedLoop(tmp_path, monkeypatch, "avatar")
    stage = loop.stages[0]
    client = await loop.open()
    await client.media(1)
    await loop.run()
    await client.prompt(2)
    await loop.settle()
    await loop.tick()
    assert stage.encoder.finish(fail=True)
    await assert_still_works(client, stage)
    assert client.outcomes[-1]["type"] == "prompt.failed" and stage.prompt == 1
    if change_portrait:
        await client.image(5)
        await loop.run()
        assert not stage.encoder.jobs
    await client.prompt(2)
    await client.prompt(2)  # A retry already in flight must still be deduplicated.
    await loop.run()
    await assert_still_works(client, stage)
    assert stage.prompt == 2
    assert stage.images == ([5] if change_portrait else [1])
    await client.prompt(2)
    await assert_still_works(client, stage)
    assert [u["type"] for u in client.outcomes if u["type"].startswith("prompt.")] == [
        "prompt.failed",
        "prompt.applied",
    ]
    await loop.shutdown()


# --------------------------------------------------------------------------- #
# Known limits                                                                #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.xfail(strict=True, reason="nothing bounds the units that wait for a slow stage")
async def test_a_stalled_stage_bounds_the_backlog(tmp_path, monkeypatch) -> None:
    loop = ClosedLoop(tmp_path, monkeypatch, "avatar")
    client = await loop.open()
    await client.media(1)
    await loop.run()
    for _ in range(100):
        await client.media(3)
        await loop.settle()
    (stream,) = loop.orchestrator._diffusion_streams._streams.values()
    waiting = len(stream.pending)
    await loop.shutdown()
    assert waiting < 200


@pytest.mark.asyncio
@pytest.mark.xfail(strict=True, reason="a unit's age counts from its append, so a backlog can expire while it drains")
async def test_closing_with_a_backlog_renders_all_of_it(tmp_path, monkeypatch) -> None:
    loop = ClosedLoop(tmp_path, monkeypatch, "avatar")
    client = await loop.open(input_clock_unit_max_s=0.5, input_clock_unit_timeout_s=60.0)
    await client.media(6)
    await client.send(commands.CloseSession())
    await loop.settle()
    for _ in range(12):
        await asyncio.sleep(0.15)  # a chunk well within its own limit
        await loop.tick()
    await client.collect()
    await loop.shutdown()
    assert len(client.deltas) == 6
