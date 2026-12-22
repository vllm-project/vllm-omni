# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Portable client contracts. No screen, input device, network or backend."""

import json
import time
from io import BytesIO

import pytest

pytest.importorskip("PIL")
from PIL import Image

from apps.vlive.client import records
from apps.vlive.client.control import Frame, Gate, Pacer
from apps.vlive.client.media import Media
from apps.vlive.client.responses import Draft
from apps.vlive.core.desktop.actions import Action, decode, receipt
from apps.vlive.core.desktop.evidence import stable
from apps.vlive.core.tool_protocol import AwaitReceipt, decode_receipt

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


@pytest.mark.parametrize(
    ("name", "args", "value"),
    [
        ("click", {"x": 0, "y": 1000}, (0, 1000)),
        ("drag", dict(x1=0, y1=1, x2=77, y2=88), (0, 1, 77, 88)),
        ("type_text", dict(text="Hello, world: !"), "Hello, world: !"),
        ("swipe", dict(direction="RIGHT"), "right"),
        ("scroll", dict(lines=-2), -2),
        ("open_app", dict(name="Test App"), "Test App"),
    ],
)
def test_direct(name, args, value):
    assert decode(name, json.dumps(args)) == Action(name, value)


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("click", '{"x":1,"x":2,"y":1}'),
        ("click", '{"x":false,"y":2}'),
        ("click", '{"x":1001,"y":0}'),
        ("click", '{"x":2,"y":3,"z":4}'),
        ("open_app", '{"name":"../x"}'),
        ("key", '{"key":""}'),
        ("scroll", '{"lines":0}'),
        ("type_text", '{"text":"a\\nb"}'),
        ("swipe", '{"direction":"back"}'),
    ],
)
def test_reject(name, raw):
    with pytest.raises(ValueError):
        decode(name, raw)


def test_received_is_not_dispatched():
    pending = AwaitReceipt("call", "click", "posted", None)
    assert decode_receipt(receipt("posted"), pending).accepted
    assert decode_receipt(receipt("failed", "missing", "unavailable"), pending).can_replan
    assert not decode_receipt(receipt("failed", "unknown"), pending).can_replan


def test_only_completed_unique_calls_are_executable():
    draft = Draft(1, None, 10)
    item = dict(type="function_call", name="key", call_id="call", arguments='{"key":"TAB"}', status="completed")
    seen: set[str] = set()
    response = dict(status="completed", output=[item])
    for change in (
        dict(status="cancelled"),
        dict(output=[dict(item, status="in_progress")]),
        dict(output=[item, item]),
        dict(metadata={"task_state": "matched"}),
    ):
        with pytest.raises(ValueError):
            draft.complete({**response, **change}, decode, seen)
    assert not seen
    assert draft.complete(response, decode, seen) == [("call", Action("key", "TAB"))]
    with pytest.raises(ValueError):
        draft.complete(response, decode, seen)
    text = "CLICK 0 0"
    message = dict(type="message", role="assistant", content=[dict(type="output_text", text=text)])
    assert Draft(1, None, 10, text).complete(dict(status="completed", output=[message]), decode, seen) == []


def frame(i=1):
    return Frame(f"v{i}", time.monotonic_ns(), b"image", (1,))


def test_authority_and_post_action_review():
    g = Gate(True)
    a = Action("key", "TAB")
    f = frame()
    g.latest = f
    g.submitted(f)
    with pytest.raises(ValueError):
        g.reserve("a", 0, f, a)
    g.ready = True
    g.reserve("a", 0, f, a)
    assert g.post_count == 0
    g.posted("a", f, "posted")
    assert g.post_count == 1
    meta = dict(task_state="matched", action_response="a", before_frame="v1", review_frame="v2", effect="changed")
    assert g.review(meta, f) == "unconfirmed"
    newer = frame(2)
    assert g.review(meta, newer) == "matched"
    assert g.review(dict(meta, effect="unrelated"), newer) == "unconfirmed"
    assert g.review(dict(meta, action_response="b"), newer) == "unconfirmed"
    g.interrupt()
    assert g.review(meta, newer) == "unconfirmed"
    assert not g.ready and not g.sent
    g.ready = True
    g.latest = frame(3)
    g.submitted(g.latest)
    for key, epoch in (("a", 1), ("b", 0)):
        with pytest.raises(ValueError):
            g.reserve(key, epoch, g.latest, a)
    g.interrupt(stop=True)
    assert not g.active


def test_target_region():
    def image(box):
        data = BytesIO()
        im = Image.new("L", (200, 200))
        im.paste(255, box)
        im.save(data, format="PNG")
        return data.getvalue()

    original = image((0, 0, 8, 8))
    assert stable(original, image((0, 0, 15, 15)), [(500, 500)])
    assert not stable(original, image((82, 82, 118, 118)), [(500, 500)])


def test_pacer_and_new_speech():
    p = Pacer()
    p.last = 1
    p.submitted = 10
    assert not p.allow(600_000_001)
    p.advance(11)
    assert p.progress == 0
    p.advance(9)
    assert p.allow(150_000_001)
    gate = Gate(True)
    media = Media(None, type("Wire", (), {"ticket": None})(), gate, True, 20, lambda manual: gate.interrupt())
    for i, mark in enumerate("....s", 1):
        media.voice(mark, i)
    assert not gate.ready
    media.audio_submitted(5)
    assert gate.ready
    media.voice("e", 21)
    media.voice("s", 22)
    assert gate.epoch == 1 and not gate.ready
    media.audio_submitted(21)
    assert not gate.ready
    media.audio_submitted(22)
    assert gate.ready
    gate.interrupt()
    for i, mark in enumerate("vvqqe", 23):
        assert media.voice(mark, i) == "."
        media.audio_submitted(i)
        assert not gate.ready
    assert media.voice("s", 28) == "s"
    media.audio_submitted(28)
    assert gate.ready


def test_private_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(records, "LOGS", tmp_path)
    monkeypatch.setattr(records.Path, "home", lambda: tmp_path)
    store = records.Records(123, True, True)
    store.update(5, state="posted")
    store.update(5, text="turn")
    store.update(5, text="turn")
    assert len(store.log.read_text().splitlines()) == 1
    assert store.path.stat().st_mode & 0o077 == 0
    assert records.Records(123, True, True).history == [dict(text="turn", state="posted")]
    assert not records.Records(123, False, True).history


def test_pcm_boundary():
    from apps.vlive.core.audio.pcm import SAMPLES, signal

    quiet = (240).to_bytes(2, "little") * SAMPLES
    voice = (241).to_bytes(2, "little") * SAMPLES
    assert signal(quiet) == (240, False)
    assert signal(voice) == (241, True)
    with pytest.raises(ValueError):
        signal(voice[:-1])


def test_staged_client_preserves_omni_effect_identity():
    import hashlib

    from apps.vlive.core.desktop.effects import effect_key

    fn = dict(name="type_text", arguments=json.dumps({"text": "\u4e2d\u6587"}))
    canonical = 'type_text\0{"text":"\u4e2d\u6587"}'
    assert effect_key(fn) == hashlib.sha256(canonical.encode()).digest()
