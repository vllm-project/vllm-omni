# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Golden parity between the native wire codec and an independent struct/hmac model."""

import hashlib
import hmac
import struct

import _omni_control as oc
import pytest

KEY = bytes(range(32))
MAGIC = 0x574E4D4F
SCHEMA = {
    1: (
        "omni-wire/1;magic:u32;proto_ver:u16;field_count:u16;schema_hash:u64;"
        "req_id:str16;stage_id:u32;payload:bytes32;"
        "events:submit=1,cancel=2,chunk=3,ack=4;refs:shm96=1,ondemand112=2"
    ),
    2: (
        "omni-wire/2;magic:u32;proto_ver:u16;field_count:u16;schema_hash:u64;"
        "req_id:str16;stage_id:u32;epoch:u64;payload:bytes32;"
        "events:submit=1,cancel=2,chunk=3,ack=4,resume=5;refs:shm96=1,ondemand112=2"
    ),
}
FIELD_COUNT = {1: 7, 2: 8}
DTYPE_CODES = {
    "bool": 1,
    "uint8": 2,
    "int8": 3,
    "int16": 4,
    "int32": 5,
    "int64": 6,
    "float16": 7,
    "bfloat16": 8,
    "float32": 9,
    "float64": 10,
    "complex64": 11,
    "complex128": 12,
    "float8_e4m3fn": 13,
    "float8_e5m2": 14,
    "uint16": 15,
    "uint32": 16,
    "uint64": 17,
}
POOL = dict(
    offset=4096,
    nbytes=48,
    monotonic_id=0x0102030405060708,
    shape=[2, 3, 4],
    dtype="bfloat16",
    pool_id=7,
    generation=3,
    slot_id=5,
)
BOUNDS = dict(pool_id=7, generation=3, pool_size=1 << 20, slot_count=16)
ON_DEMAND = dict(shm_name="/omni_od_7_42", nbytes=64000, monotonic_id=42, shape=[1, 16000], dtype="float32")

GOLDEN_POOL = (
    "001000000000000030000000000000000807060504030201020000000000000003000000000000000400000000000000"
    "000000000000000000000000000000000000000000000000f68f527edf0a2c1dfcbe0c9395d9e4d80700030005000803"
)
GOLDEN_ON_DEMAND = (
    "2f6f6d6e695f6f645f375f3432000000000000000000000000000000000000fa0000000000002a0000000000000001000000"
    "00000000803e00000000000000000000000000000000000000000000000000000000000000000000000000000902e4631fe1"
    "99b2d8aa10c849b11bb52172"
)
GOLDEN_CANCEL_V1 = "4f4d4e5701000700e9276532be4dbb6205007265712d3100000000020000000202"
GOLDEN_ACK_V2 = "4f4d4e570200080002aafabb414e52b605007265712d3202000000040000000000000009000000040400000000000000"
GOLDEN_SLOT = "0200000001000000020000000100000088776655443322110000000000000000" + "00" * 32


def schema_hash(version):
    return struct.unpack("<Q", hashlib.sha256(SCHEMA[version].encode()).digest()[:8])[0]


def tag(label, message, key=KEY):
    return hmac.new(key, label + message, hashlib.sha256).digest()[:16]


def ref_pool(offset, nbytes, monotonic_id, shape, dtype, pool_id, generation, slot_id, key=KEY):
    dims = list(shape) + [0] * (6 - len(shape))
    head = struct.pack("<QQQ6Q", offset, nbytes, monotonic_id, *dims)
    tail = struct.pack("<HHHBB", pool_id, generation, slot_id, DTYPE_CODES[dtype], len(shape))
    return head + tag(b"omni-wire/shm-handle/1", head + tail, key) + tail


def ref_on_demand(shm_name, nbytes, monotonic_id, shape, dtype, key=KEY):
    dims = list(shape) + [0] * (6 - len(shape))
    body = shm_name.encode().ljust(30, b"\0") + struct.pack(
        "<QQ6QBB", nbytes, monotonic_id, *dims, DTYPE_CODES[dtype], len(shape)
    )
    return body + tag(b"omni-wire/on-demand-handle/1", body, key)


def ref_envelope(version, req_id, stage_id, epoch, payload):
    req = req_id.encode()
    out = struct.pack("<IHHQH", MAGIC, version, FIELD_COUNT[version], schema_hash(version), len(req))
    out += req + struct.pack("<I", stage_id)
    if version == 2:
        out += struct.pack("<Q", epoch)
    return out + struct.pack("<I", len(payload)) + payload


def ref_refs(refs):
    return struct.pack("<H", len(refs)) + b"".join(bytes([1 if len(r) == 96 else 2]) + r for r in refs)


def cases():
    pool = ref_pool(**POOL)
    od = ref_on_demand(**ON_DEMAND)
    return [
        (
            2,
            "req-1",
            1,
            9,
            {"kind": "submit", "params": b"\x01\x02", "refs": [pool]},
            b"\x01" + struct.pack("<I", 2) + b"\x01\x02" + ref_refs([pool]),
        ),
        (1, "req-1", 0, 0, {"kind": "cancel", "reason": "timeout"}, b"\x02\x02"),
        (
            2,
            "req-2",
            2,
            4,
            {"kind": "chunk", "seq": 3, "last": True, "inline": b"hi", "refs": [od]},
            b"\x03" + struct.pack("<QBI", 3, 1, 2) + b"hi" + ref_refs([od]),
        ),
        (2, "req-2", 2, 4, {"kind": "ack", "next_seq": 4}, b"\x04" + struct.pack("<Q", 4)),
        (
            2,
            "req-2",
            2,
            5,
            {"kind": "resume", "prev_epoch": 4, "next_seq": 4},
            b"\x05" + struct.pack("<QQ", 4, 4),
        ),
    ]


def test_wire_constants_and_schema_hashes():
    assert oc.WIRE_MAGIC == MAGIC
    assert struct.pack("<I", oc.WIRE_MAGIC) == b"OMNW"
    assert (oc.WIRE_PREVIOUS_PROTO_VERSION, oc.WIRE_PROTO_VERSION) == (1, 2)
    assert (oc.WIRE_SHM_HANDLE_LEN, oc.WIRE_ON_DEMAND_HANDLE_LEN, oc.WIRE_SLOT_HEADER_LEN) == (96, 112, 64)
    assert oc.WIRE_DTYPES == tuple(DTYPE_CODES)
    assert oc.wire_schema_hash(1) == schema_hash(1) == 0x62BB4DBE326527E9
    assert oc.wire_schema_hash(2) == schema_hash(2) == 0xB6524E41BBFAAA02
    for version in (0, 3):
        with pytest.raises(oc.WireError):
            oc.wire_schema_hash(version)
    assert issubclass(oc.WireAuthenticationError, oc.WireError)
    assert issubclass(oc.WireError, ValueError)


def test_wire_pool_handle_golden_parity():
    native = oc.wire_sign_shm_handle(KEY, **POOL, pool_size=BOUNDS["pool_size"], slot_count=BOUNDS["slot_count"])
    assert native == ref_pool(**POOL) == bytes.fromhex(GOLDEN_POOL)
    fields = oc.wire_verify_shm_handle(KEY, native, **BOUNDS)
    assert fields == {**POOL, "shape": (2, 3, 4)}


def test_wire_pool_handle_rejects_tampering_and_wrong_key():
    good = ref_pool(**POOL)
    for i in list(range(72)) + list(range(88, 94)):
        bad = bytearray(good)
        bad[i] ^= 0x01
        with pytest.raises(oc.WireError):
            oc.wire_verify_shm_handle(KEY, bytes(bad), **BOUNDS)
    bad = bytearray(good)
    bad[87] ^= 0x80
    with pytest.raises(oc.WireAuthenticationError):
        oc.wire_verify_shm_handle(KEY, bytes(bad), **BOUNDS)
    with pytest.raises(oc.WireAuthenticationError):
        oc.wire_verify_shm_handle(b"\x09" * 32, good, **BOUNDS)
    forged = ref_pool(**POOL, key=b"\x09" * 32)
    with pytest.raises(oc.WireAuthenticationError):
        oc.wire_verify_shm_handle(KEY, forged, **BOUNDS)


def test_wire_pool_handle_bounds_generation_and_overflow():
    with pytest.raises(oc.WireError, match="generation"):
        oc.wire_verify_shm_handle(KEY, ref_pool(**POOL), **{**BOUNDS, "generation": 4})
    with pytest.raises(oc.WireError, match="pool_id"):
        oc.wire_verify_shm_handle(KEY, ref_pool(**POOL), **{**BOUNDS, "pool_id": 8})
    with pytest.raises(oc.WireError, match="offset"):
        oc.wire_verify_shm_handle(KEY, ref_pool(**POOL), **{**BOUNDS, "pool_size": 4096 + 47})
    with pytest.raises(oc.WireError, match="slot_id"):
        oc.wire_verify_shm_handle(KEY, ref_pool(**POOL), **{**BOUNDS, "slot_count": 5})
    overflow = {**POOL, "offset": (1 << 64) - 8}
    with pytest.raises(oc.WireError, match="overflow"):
        oc.wire_verify_shm_handle(KEY, ref_pool(**overflow), **{**BOUNDS, "pool_size": (1 << 64) - 1})
    with pytest.raises(oc.WireError, match="nbytes"):
        oc.wire_sign_shm_handle(KEY, **{**POOL, "nbytes": 47}, pool_size=1 << 20, slot_count=16)
    with pytest.raises(oc.WireError, match="overflow"):
        oc.wire_sign_shm_handle(KEY, **{**POOL, "shape": [1 << 63, 4], "nbytes": 0}, pool_size=1 << 20, slot_count=16)
    with pytest.raises(oc.WireError, match="ndim"):
        oc.wire_sign_shm_handle(KEY, **{**POOL, "shape": [1] * 7, "nbytes": 2}, pool_size=1 << 20, slot_count=16)
    with pytest.raises(oc.WireError, match="monotonic_id"):
        oc.wire_sign_shm_handle(KEY, **{**POOL, "monotonic_id": 0}, pool_size=1 << 20, slot_count=16)
    with pytest.raises(oc.WireError, match="dtype"):
        oc.wire_sign_shm_handle(KEY, **{**POOL, "dtype": "float128"}, pool_size=1 << 20, slot_count=16)
    trailing_dim = bytearray(ref_pool(**POOL))
    trailing_dim[24 + 8 * 4] = 1
    with pytest.raises(oc.WireError, match="shape"):
        oc.wire_verify_shm_handle(KEY, bytes(trailing_dim), **BOUNDS)
    with pytest.raises(oc.WireError, match="96 bytes"):
        oc.wire_verify_shm_handle(KEY, ref_pool(**POOL)[:95], **BOUNDS)


def test_wire_on_demand_handle_golden_parity_and_limits():
    native = oc.wire_sign_on_demand_handle(KEY, **ON_DEMAND, max_nbytes=1 << 20)
    assert native == ref_on_demand(**ON_DEMAND) == bytes.fromhex(GOLDEN_ON_DEMAND)
    fields = oc.wire_verify_on_demand_handle(KEY, native, max_nbytes=64000)
    assert fields == {**ON_DEMAND, "shape": (1, 16000)}
    with pytest.raises(oc.WireError, match="exceeds limit"):
        oc.wire_verify_on_demand_handle(KEY, native, max_nbytes=63999)
    bad = bytearray(native)
    bad[100] ^= 1
    with pytest.raises(oc.WireAuthenticationError):
        oc.wire_verify_on_demand_handle(KEY, bytes(bad), max_nbytes=1 << 20)
    for name in ["", "/", "noslash", "/a/b", "/a b", "/" + "x" * 30]:
        with pytest.raises(oc.WireError):
            oc.wire_sign_on_demand_handle(KEY, **{**ON_DEMAND, "shm_name": name}, max_nbytes=1 << 20)
    longest = "/" + "x" * 29
    raw = oc.wire_sign_on_demand_handle(KEY, **{**ON_DEMAND, "shm_name": longest}, max_nbytes=1 << 20)
    assert raw == ref_on_demand(**{**ON_DEMAND, "shm_name": longest})
    garbage_after_nul = bytearray(native)
    garbage_after_nul[20] = ord("z")
    with pytest.raises(oc.WireError, match="shm_name"):
        oc.wire_verify_on_demand_handle(KEY, bytes(garbage_after_nul), max_nbytes=1 << 20)
    with pytest.raises(oc.WireError):
        oc.wire_sign_on_demand_handle(KEY, **{**ON_DEMAND, "shape": [0], "nbytes": 0}, max_nbytes=1 << 20)


@pytest.mark.parametrize("version,req_id,stage_id,epoch,event,payload", cases())
def test_wire_envelope_golden_parity(version, req_id, stage_id, epoch, event, payload):
    expected = ref_envelope(version, req_id, stage_id, epoch, payload)
    native = oc.wire_encode_envelope(req_id, stage_id, epoch, event, proto_ver=version)
    assert native == expected
    decoded = oc.wire_decode_envelope(expected)
    assert decoded == {
        "proto_ver": version,
        "req_id": req_id,
        "stage_id": stage_id,
        "epoch": epoch,
        "event": event,
    }


def test_wire_envelope_matches_checked_in_vectors():
    assert ref_envelope(1, "req-1", 0, 0, b"\x02\x02") == bytes.fromhex(GOLDEN_CANCEL_V1)
    assert ref_envelope(2, "req-2", 2, 4, b"\x04" + struct.pack("<Q", 4)) == bytes.fromhex(GOLDEN_ACK_V2)
    assert oc.wire_encode_envelope("req-2", 2, 4, {"kind": "ack", "next_seq": 4}) == bytes.fromhex(GOLDEN_ACK_V2)


def test_wire_envelope_header_is_strict():
    good = bytes.fromhex(GOLDEN_ACK_V2)
    cases = {
        "magic": b"XMNW" + good[4:],
        "version 0": good[:4] + struct.pack("<H", 0) + good[6:],
        "version 3": good[:4] + struct.pack("<H", 3) + good[6:],
        "field count": good[:6] + struct.pack("<H", 7) + good[8:],
        "schema hash": good[:8] + struct.pack("<Q", schema_hash(1)) + good[16:],
        "trailing": good + b"\x00",
        "kind": good[:-9] + b"\x06" + good[-8:],
        "payload length": good[:-13] + struct.pack("<I", 1 << 31) + good[-9:],
        "req utf8": good[:18] + b"\xff" + good[19:],
    }
    for frame in cases.values():
        with pytest.raises(oc.WireError):
            oc.wire_decode_envelope(frame)
    for cut in range(len(good)):
        with pytest.raises(oc.WireError):
            oc.wire_decode_envelope(good[:cut])
    v1_resume = ref_envelope(1, "r", 0, 0, b"\x05" + struct.pack("<QQ", 0, 0))
    with pytest.raises(oc.WireError, match="event kind"):
        oc.wire_decode_envelope(v1_resume)
    bad_reason = ref_envelope(1, "r", 0, 0, b"\x02\x05")
    with pytest.raises(oc.WireError, match="cancel reason"):
        oc.wire_decode_envelope(bad_reason)
    bad_flags = ref_envelope(2, "r", 0, 0, b"\x03" + struct.pack("<QBI", 0, 2, 0) + struct.pack("<H", 0))
    with pytest.raises(oc.WireError, match="chunk flags"):
        oc.wire_decode_envelope(bad_flags)


def test_wire_envelope_refs_stay_unverified_until_checked():
    pool = bytearray(ref_pool(**POOL))
    pool[80] ^= 0xFF
    frame = ref_envelope(2, "r", 0, 1, b"\x01" + struct.pack("<I", 0) + ref_refs([bytes(pool)]))
    decoded = oc.wire_decode_envelope(frame)
    (raw,) = decoded["event"]["refs"]
    with pytest.raises(oc.WireAuthenticationError):
        oc.wire_verify_shm_handle(KEY, raw, **BOUNDS)


def test_wire_encode_rejects_bad_events():
    ok = {"kind": "ack", "next_seq": 0}
    assert oc.wire_encode_envelope("r", 0, 1, ok)
    bad = [
        ("r", 0, 1, {"kind": "ack"}),
        ("r", 0, 1, {"kind": "ack", "next_seq": 0, "extra": 1}),
        ("r", 0, 1, {"kind": "nope"}),
        ("r", 0, 1, {"kind": "cancel", "reason": "bored"}),
        ("r", 0, 1, {"kind": "chunk", "seq": 0, "last": 1, "inline": b"", "refs": []}),
        ("r", 0, 1, {"kind": "submit", "params": "text", "refs": []}),
        ("r", 0, 1, {"kind": "submit", "params": b"", "refs": [b"\x00" * 95]}),
        ("r", 0, 1, {"kind": "submit", "params": b"", "refs": [ref_pool(**POOL)] * 65}),
        ("r", 0, 1, {"kind": "chunk", "seq": 0, "last": False, "inline": b"x" * (64 * 1024 + 1), "refs": []}),
        ("r", 0, 4, {"kind": "resume", "prev_epoch": 4, "next_seq": 0}),
        (" ", 0, 1, ok),
        ("x" * 257, 0, 1, ok),
    ]
    for req_id, stage_id, epoch, event in bad:
        with pytest.raises((oc.WireError, TypeError, OverflowError)):
            oc.wire_encode_envelope(req_id, stage_id, epoch, event)
    with pytest.raises(oc.WireError, match="epoch"):
        oc.wire_encode_envelope("r", 0, 1, ok, proto_ver=1)
    with pytest.raises(oc.WireError, match="resume"):
        oc.wire_encode_envelope("r", 0, 0, {"kind": "resume", "prev_epoch": 0, "next_seq": 0}, proto_ver=1)
    with pytest.raises(oc.WireError):
        oc.wire_encode_envelope("r", 0, 0, ok, proto_ver=3)


def test_wire_encode_checks_limits_before_items():
    pool = ref_pool(**POOL)
    on_demand = bytes.fromhex(GOLDEN_ON_DEMAND)

    def submit(params=b"", refs=()):
        return {"kind": "submit", "params": params, "refs": list(refs)}

    def chunk(inline=b"", refs=()):
        return {"kind": "chunk", "seq": 0, "last": False, "inline": inline, "refs": list(refs)}

    rejected = [
        (submit(params=bytearray(64 * 1024 + 1)), "params bytes 65537 exceeds limit 65536"),
        (chunk(inline=bytearray(64 * 1024 + 1)), "inline bytes 65537 exceeds limit 65536"),
        (submit(refs=[object()] * 65), "refs 65 exceeds limit 64"),
        (chunk(refs=[None] * 65), "refs 65 exceeds limit 64"),
        (submit(refs=[pool, bytearray(1 << 20)]), "handle must be 96 or 112 bytes"),
        (chunk(refs=[on_demand, pool + b"\x00"]), "handle must be 96 or 112 bytes"),
        (submit(refs=[pool[:-1]]), "handle must be 96 or 112 bytes"),
        (submit(params="text"), "must be bytes"),
        (submit(refs=[pool, "x" * 96]), "each ref must be handle bytes"),
    ]
    for event, message in rejected:
        with pytest.raises(oc.WireError, match=message):
            oc.wire_encode_envelope("r", 0, 1, event)
    with pytest.raises(oc.WireError, match="req_id bytes 257 exceeds limit 256"):
        oc.wire_encode_envelope("x" * 257, 0, 1, submit(refs=[None] * 65))

    at_limit = [
        submit(params=b"p" * (64 * 1024), refs=[pool] * 64),
        chunk(inline=b"i" * (64 * 1024), refs=[on_demand] * 64),
    ]
    for event in at_limit:
        frame = oc.wire_encode_envelope("x" * 256, 0, 1, event)
        assert oc.wire_decode_envelope(frame)["event"] == event
    as_bytearray = submit(params=bytearray(b"p"), refs=[bytearray(pool), bytearray(on_demand)])
    assert oc.wire_encode_envelope("r", 0, 1, as_bytearray) == oc.wire_encode_envelope(
        "r", 0, 1, submit(params=b"p", refs=[pool, on_demand])
    )


def test_wire_sign_checks_rank_before_dims():
    for sign, extra in [
        (oc.wire_sign_shm_handle, {**POOL, "pool_size": 1 << 20, "slot_count": 16}),
        (oc.wire_sign_on_demand_handle, {**ON_DEMAND, "max_nbytes": 1 << 20}),
    ]:
        with pytest.raises(oc.WireError, match="ndim 7 exceeds limit 6"):
            sign(KEY, **{**extra, "shape": ["x"] * 7})
        with pytest.raises(TypeError):
            sign(KEY, **{**extra, "shape": ["x"]})


def test_wire_on_demand_name_rejects_nul():
    trailing = "/" + "x" * 28 + "\x00"
    for name in ["\x00", "/\x00", "/omni_od_7_42\x00", "/omni_od_7_42\x00\x00", "/omni\x00od", "\x00/omni", trailing]:
        with pytest.raises(oc.WireError, match="must not contain NUL"):
            oc.wire_sign_on_demand_handle(KEY, **{**ON_DEMAND, "shm_name": name}, max_nbytes=1 << 20)
    golden = bytes.fromhex(GOLDEN_ON_DEMAND)
    assert golden[13:30] == b"\x00" * 17
    assert oc.wire_verify_on_demand_handle(KEY, golden, max_nbytes=1 << 20)["shm_name"] == "/omni_od_7_42"


def test_wire_slot_header_golden_parity():
    native = oc.wire_encode_slot_header(
        state="published",
        reader_count=1,
        expected_readers=2,
        pixel_layout="rgb24",
        slot_monotonic_id=0x1122334455667788,
    )
    expected = struct.pack("<IIIIQ40x", 2, 1, 2, 1, 0x1122334455667788)
    assert native == expected == bytes.fromhex(GOLDEN_SLOT)
    assert oc.wire_decode_slot_header(expected) == {
        "state": "published",
        "reader_count": 1,
        "expected_readers": 2,
        "pixel_layout": "rgb24",
        "slot_monotonic_id": 0x1122334455667788,
    }
    for frame in (
        expected[:63] + b"\x01",
        struct.pack("<I", 4) + expected[4:],
        expected[:12] + struct.pack("<I", 0x100) + expected[16:],
        expected[:63],
    ):
        with pytest.raises(oc.WireError):
            oc.wire_decode_slot_header(frame)


def test_wire_session_key_rules():
    for key in (b"\x01" * 31, b"\x01" * 33, b"\x00" * 32):
        with pytest.raises(oc.WireError):
            oc.wire_verify_shm_handle(key, ref_pool(**POOL), **BOUNDS)
