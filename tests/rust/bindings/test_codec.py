# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native ReplicaList/ReplicaEvent schema adapter against the Python coordinator path."""

import importlib
import json
import sys
import threading
import time
import types
from dataclasses import asdict, fields
from pathlib import Path

import pytest

from tests.rust._extension import native as oc

pytestmark = [pytest.mark.local_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[3]
PKG = "vllm_omni.distributed.omni_coordinator"


@pytest.fixture
def co(monkeypatch):
    monkeypatch.delenv("OMNI_WIRE_BACKEND", raising=False)
    before = set(sys.modules)
    for name, rel in (
        ("vllm_omni", ""),
        ("vllm_omni.distributed", "distributed"),
        (PKG, "distributed/omni_coordinator"),
    ):
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(ROOT / "vllm_omni" / rel)]
            sys.modules[name] = pkg
    ns = types.SimpleNamespace(
        **{
            m: importlib.import_module(f"{PKG}.{m}")
            for m in ("messages", "omni_coordinator", "omni_coord_client_for_hub", "omni_coord_client_for_stage")
        }
    )
    yield ns
    for name in set(sys.modules) - before:
        if name.split(".")[0] == "vllm_omni":
            del sys.modules[name]


def bare(cls, wire):
    obj = object.__new__(cls)
    if wire is not None:
        obj._wire = wire
    return obj


def rep(**overrides):
    base = {
        "input_addr": "tcp://h:1",
        "output_addr": "tcp://h:2",
        "stage_id": 0,
        "status": "up",
        "queue_length": 3,
        "last_heartbeat": 1.25,
        "registered_at": 0.5,
    }
    return {**base, **overrides}


def outcome(fn, *args):
    try:
        return "ok", fn(*args)
    except Exception as exc:
        return type(exc), str(exc)


def decode_both(co, monkeypatch, payload):
    hub_mod = co.omni_coord_client_for_hub
    results = []
    for wire in (None, oc):
        calls = []

        def clock():
            calls.append(1)
            return 42.0

        monkeypatch.setattr(hub_mod, "time", clock)
        hub = bare(hub_mod.OmniCoordClientForHub, wire)
        results.append((outcome(hub._decode_replica_list, payload), len(calls)))
    return results


@pytest.mark.parametrize(
    "payload",
    [
        {"replicas": [rep(), rep(input_addr="tcp://h:3", stage_id="7", status="error")], "timestamp": 9.5},
        {"replicas": [rep(queue_length=2.9, last_heartbeat="1e3", registered_at=4)]},
        {"timestamp": "3"},
        {"replicas": (rep(input_addr=5),), "extra": 1},
    ],
)
def test_replica_list_decode_matches_python(co, monkeypatch, payload):
    py, rs = decode_both(co, monkeypatch, payload)
    assert py == rs and py[0][0] == "ok" and py[1] == 1
    got = rs[0][1]
    assert type(got) is co.messages.ReplicaList
    assert all(type(r) is co.messages.ReplicaInfo and type(r.status) is co.messages.ReplicaStatus for r in got.replicas)
    assert got.timestamp == float(payload.get("timestamp", 42.0))


@pytest.mark.parametrize(
    "payload",
    [
        [],
        None,
        {"replicas": 5},
        {"replicas": [{}]},
        {"replicas": [rep(status="UP")]},
        {"replicas": [rep(stage_id=None)]},
        {"replicas": [rep(last_heartbeat="x")]},
        {"replicas": [[1]]},
        {"replicas": [], "timestamp": None},
    ],
)
def test_replica_list_decode_errors_match_python(co, monkeypatch, payload):
    (py, py_calls), (rs, rs_calls) = decode_both(co, monkeypatch, payload)
    assert py[0] != "ok" and py == rs and py_calls == rs_calls


@pytest.mark.parametrize(
    "data",
    [
        {
            "input_addr": "a",
            "output_addr": "b",
            "stage_id": 1,
            "event_type": "update",
            "status": "down",
            "queue_length": 4,
        },
        {"input_addr": 1, "output_addr": None, "stage_id": "2", "event_type": 3, "status": "up"},
        {"input_addr": "a", "output_addr": "b", "stage_id": 1, "event_type": "heartbeat"},
        {"input_addr": "a", "output_addr": "b", "stage_id": "x", "event_type": "update", "status": "up"},
        {"output_addr": "b"},
        "text",
        None,
    ],
)
def test_replica_event_decode_matches_python(co, data):
    cls = co.omni_coordinator.OmniCoordinator
    py = bare(cls, None)._parse_replica_event(data)
    rs = bare(cls, oc)._parse_replica_event(data)
    assert py == rs
    assert rs is None or type(rs) is co.messages.ReplicaEvent and type(rs.status) is co.messages.ReplicaStatus


def test_live_encoders_emit_unchanged_json(co, monkeypatch):
    m = co.messages
    infos = [m.ReplicaInfo(f"tcp://h:{i}", 'o\u00e9"', i, m.ReplicaStatus.UP, i, 1.0 / 3, 1e-308) for i in range(3)]
    infos.append(m.ReplicaInfo("tcp://h:9", "o", 9, m.ReplicaStatus.DOWN, 0, 0.0, 0.0))
    monkeypatch.setattr(co.omni_coordinator, "time", lambda: 1.0e9 + 0.1)
    frames = []
    for wire in (None, oc):
        pub = bare(co.omni_coordinator.OmniCoordinator, wire)
        pub._lock, pub._pub_lock = threading.Lock(), threading.Lock()
        pub._replicas = {r.input_addr: r for r in infos}
        pub._pub = types.SimpleNamespace(send=lambda data, flags=0: frames.append(data))
        assert pub.publish_replica_list_update()
        cli = bare(co.omni_coord_client_for_stage.OmniCoordClientForStage, wire)
        cli._send_lock, cli._closed = threading.RLock(), False
        cli._input_addr, cli._output_addr, cli._stage_id = "tcp://a", "tcp://b", 4
        cli._status, cli._queue_length = m.ReplicaStatus.ERROR, 7
        cli._socket = types.SimpleNamespace(send=lambda data, flags=0: frames.append(data))
        cli._send_event("heartbeat")
    assert frames[:2] == frames[2:]
    assert len(json.loads(frames[0])["replicas"]) == 3
    assert list(json.loads(frames[1])) == [f.name for f in fields(m.ReplicaEvent)]


def test_encoders_reject_non_dataclasses_like_asdict(co):
    for fn in (oc.replica_list_to_payload, oc.replica_event_to_payload):
        assert outcome(fn, {"replicas": []}) == outcome(asdict, {"replicas": []})
    m = co.messages
    lst = m.ReplicaList(replicas=[], timestamp=float("nan"))
    assert json.dumps(oc.replica_list_to_payload(lst)) == json.dumps(asdict(lst))


@pytest.mark.parametrize(
    "module, cls, args",
    [
        ("omni_coordinator", "OmniCoordinator", ("tcp://127.0.0.1:0", "tcp://127.0.0.1:0")),
        ("omni_coord_client_for_hub", "OmniCoordClientForHub", ("tcp://127.0.0.1:1",)),
        ("omni_coord_client_for_stage", "OmniCoordClientForStage", ("tcp://127.0.0.1:1", "a", "b", 0)),
    ],
)
def test_backend_selected_before_side_effects(co, monkeypatch, module, cls, args):
    mod = getattr(co, module)
    monkeypatch.setattr(mod.zmq, "Context", lambda: (_ for _ in ()).throw(LookupError("zmq touched")))
    monkeypatch.setenv("OMNI_WIRE_BACKEND", "bogus")
    with pytest.raises(ValueError, match="OMNI_WIRE_BACKEND"):
        getattr(mod, cls)(*args)
    monkeypatch.setenv("OMNI_WIRE_BACKEND", "rust")
    obj = object.__new__(getattr(mod, cls))
    with pytest.raises(LookupError, match="zmq touched"):
        obj.__init__(*args)
    assert obj._wire is oc


def test_live_zmq_roundtrip_with_native_wire(co, monkeypatch):
    monkeypatch.setenv("OMNI_WIRE_BACKEND", "rust")
    coord = co.omni_coordinator.OmniCoordinator("tcp://127.0.0.1:0", "tcp://127.0.0.1:0")
    hub = stage = None
    try:
        hub = co.omni_coord_client_for_hub.OmniCoordClientForHub(coord.pub_zmq_addr)
        stage = co.omni_coord_client_for_stage.OmniCoordClientForStage(
            coord.router_zmq_addr, "tcp://in", "tcp://out", 2
        )
        deadline = time.monotonic() + 10
        while not hub.get_replicas_for_stage(2).replicas and time.monotonic() < deadline:
            coord.publish_replica_list_update()
            time.sleep(0.05)
        (got,) = hub.get_replicas_for_stage(2).replicas
        assert (got.input_addr, got.output_addr, got.status) == ("tcp://in", "tcp://out", co.messages.ReplicaStatus.UP)
        assert all(o._wire is oc for o in (coord, hub, stage))
    finally:
        for obj in (stage, hub, coord):
            if obj is not None:
                obj.close()
