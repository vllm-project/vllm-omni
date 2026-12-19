# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import msgpack
import msgspec
import numpy as np
import pytest

from vllm_omni.protocol import numpy_msgpack

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    "scalar",
    [
        np.datetime64(123, "ns"),
        np.datetime64(-123, "ns"),
        np.datetime64(0, "ns"),
        np.datetime64("NaT", "ns"),
        np.datetime64("NaT"),
        np.datetime64("NaT", ("ms", 5)),
        np.datetime64("2026-12-12", "D"),
        np.datetime64("2026-12-12T00:00:00", "s"),
        np.datetime64("2026-12-12T00:00:00.123", "ms"),
        np.datetime64("2026-12-12T00:00:00.123456", "us"),
        np.datetime64(42, ("ms", 5)),
        np.datetime64(-42, ("ms", 5)),
        np.datetime64(2**63 - 1, "ns"),
        np.datetime64(-(2**63) + 1, "ns"),
        np.timedelta64(123, "ns"),
        np.timedelta64(-123, "ns"),
        np.timedelta64(0, "ns"),
        np.timedelta64("NaT", "ns"),
        np.timedelta64("NaT"),
        np.timedelta64("NaT", ("ms", 5)),
        np.timedelta64(123),
        np.timedelta64(-123),
        np.timedelta64(5, "s"),
        np.timedelta64(7, "D"),
        np.timedelta64(3, ("ms", 5)),
        np.timedelta64(-3, ("ms", 5)),
        np.timedelta64(2**63 - 1, "ns"),
        np.timedelta64(-(2**63) + 1, "ns"),
    ],
)
def test_temporal_scalar_round_trip_preserves_unit_and_value(scalar: np.generic) -> None:
    decoded = numpy_msgpack.unpack(numpy_msgpack.pack({"value": scalar}))["value"]

    assert type(decoded) is type(scalar)
    assert decoded.dtype == scalar.dtype
    assert int(decoded.view("i8")) == int(scalar.view("i8"))
    if np.isnat(scalar):
        assert np.isnat(decoded)
    else:
        assert decoded == scalar


@pytest.mark.parametrize(
    ("wire_dtype", "wire_data", "expected"),
    [
        (">M8[ns]", 123, np.datetime64(123, "ns")),
        (">m8[5ms]", -3, np.timedelta64(-3, ("ms", 5))),
        ("<M8[ns]", None, np.datetime64("NaT", "ns")),
        ("<M8", None, np.datetime64("NaT")),
        ("<m8[ns]", None, np.timedelta64("NaT", "ns")),
        ("<m8", None, np.timedelta64("NaT")),
        ("<M8[ns]", "NaT", np.datetime64("NaT", "ns")),
        ("<M8[D]", "2026-12-12", np.datetime64("2026-12-12", "D")),
        ("<M8[s]", "2026-12-12T00:00:00", np.datetime64("2026-12-12T00:00:00", "s")),
        ("<m8[s]", "NaT", np.timedelta64("NaT", "s")),
        ("<m8[s]", "PT5S", np.timedelta64(5, "s")),
        ("<m8[s]", "-PT5S", np.timedelta64(-5, "s")),
        ("<m8[s]", "PT0S", np.timedelta64(0, "s")),
        ("<m8[W]", "P35D", np.timedelta64(5, "W")),
        ("<m8[D]", "P5D", np.timedelta64(5, "D")),
        ("<m8[h]", "PT18000S", np.timedelta64(5, "h")),
        ("<m8[m]", "PT300S", np.timedelta64(5, "m")),
        ("<m8[ms]", "PT0.005S", np.timedelta64(5, "ms")),
        ("<m8[us]", "P1DT2H3M4.000005S", np.timedelta64(93784000005, "us")),
        ("<m8[5ms]", "PT0.025S", np.timedelta64(5, ("ms", 5))),
        (">m8[s]", "PT5S", np.timedelta64(5, "s")),
    ],
)
def test_unpack_temporal_scalar_wire_compatibility(wire_dtype: str, wire_data: object, expected: np.generic) -> None:
    payload = {b"__npgeneric__": True, b"dtype": wire_dtype, b"data": wire_data}
    decoded = numpy_msgpack.unpack(msgspec.msgpack.encode(payload))

    assert type(decoded) is type(expected)
    assert decoded.dtype == expected.dtype
    if np.isnat(expected):
        assert np.isnat(decoded)
    else:
        assert decoded == expected


@pytest.mark.parametrize(
    ("wire_dtype", "wire_data"),
    [
        ("<M8[ns]", True),
        ("<M8[ns]", 1.5),
        ("<M8[ns]", [1, 2]),
        ("<M8[ns]", {"ticks": 1}),
        ("<M8", 123),
        ("<m8[ns]", False),
        ("<m8[s]", "not-a-duration"),
        ("<m8[Y]", "PT5S"),
    ],
)
def test_unpack_rejects_invalid_temporal_scalar_data(wire_dtype: str, wire_data: object) -> None:
    payload = {b"__npgeneric__": True, b"dtype": wire_dtype, b"data": wire_data}
    with pytest.raises(ValueError):
        numpy_msgpack.unpack(msgspec.msgpack.encode(payload))


@pytest.mark.parametrize(
    "scalar",
    [
        np.bool_(True),
        np.bool_(False),
        np.int8(-5),
        np.uint8(255),
        np.int64(-(2**63)),
        np.uint64(2**64 - 1),
        np.float16(1.5),
        np.float32(3.5),
        np.float64(3.141592653589793),
        np.str_("hello"),
        np.bytes_(b"hello"),
    ],
)
def test_non_temporal_scalar_round_trip(scalar: np.generic) -> None:
    decoded = numpy_msgpack.unpack(numpy_msgpack.pack({"scalar": scalar}))["scalar"]
    assert type(decoded) is type(scalar)
    assert decoded.dtype == scalar.dtype
    assert decoded == scalar


def test_zero_dim_temporal_ndarray_remains_ndarray() -> None:
    arr_dt = np.array(np.datetime64(123, "ns"))
    arr_td = np.array(np.timedelta64(-45, ("ms", 5)))
    decoded = numpy_msgpack.unpack(numpy_msgpack.pack({"dt": arr_dt, "td": arr_td}))

    assert isinstance(decoded["dt"], np.ndarray)
    assert decoded["dt"].shape == ()
    assert decoded["dt"].dtype == arr_dt.dtype
    assert decoded["dt"][()] == arr_dt[()]

    assert isinstance(decoded["td"], np.ndarray)
    assert decoded["td"].shape == ()
    assert decoded["td"].dtype == arr_td.dtype
    assert decoded["td"][()] == arr_td[()]


@pytest.mark.parametrize(
    "unsupported",
    [
        np.complex64(1 + 2j),
        np.complex128(1 + 2j),
        np.array([1 + 2j], dtype=np.complex64),
        np.zeros(1, dtype=[("a", "<i4"), ("b", "<f4")]),
        np.array(["x"], dtype=object),
    ],
)
def test_unsupported_dtypes_rejected_on_pack(unsupported: object) -> None:
    with pytest.raises(ValueError, match="Unsupported dtype"):
        numpy_msgpack.pack({"v": unsupported})


def _install_generator_pairs_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate pure-Python msgpack <= 1.1.x fallback passing a generator to object_pairs_hook."""
    real_unpackb = msgpack.unpackb

    def unpackb_with_generator(data: bytes, **kwargs: object) -> object:
        hook = kwargs.get("object_pairs_hook")
        if callable(hook):
            kwargs["object_pairs_hook"] = lambda pairs: hook((k, v) for k, v in pairs)
        return real_unpackb(data, **kwargs)

    monkeypatch.setattr(numpy_msgpack.msgpack, "unpackb", unpackb_with_generator)


def test_unpack_handles_generator_object_pairs_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_generator_pairs_hook(monkeypatch)

    payload = {
        "endpoint": "reset",
        "ts": np.datetime64(123, "ns"),
        "dur": np.timedelta64(5, ("ms", 5)),
        "scalar": np.float32(2.5),
        "arr": np.arange(4, dtype=np.float32).reshape(2, 2),
        "nested": [{"ok": np.bool_(True)}],
    }

    decoded = numpy_msgpack.unpack(numpy_msgpack.pack(payload))

    assert decoded["endpoint"] == "reset"
    assert decoded["ts"] == payload["ts"]
    assert decoded["ts"].dtype == payload["ts"].dtype
    assert decoded["dur"] == payload["dur"]
    assert decoded["dur"].dtype == payload["dur"].dtype
    assert decoded["scalar"] == np.float32(2.5)
    np.testing.assert_array_equal(decoded["arr"], payload["arr"])
    assert decoded["nested"][0]["ok"] == np.bool_(True)


def test_unpack_rejects_duplicate_keys_with_generator_object_pairs_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_generator_pairs_hook(monkeypatch)

    duplicate_map = b"\x82\xa1k\x01\xa1k\x02"
    with pytest.raises(ValueError, match="Duplicate MessagePack map keys"):
        numpy_msgpack.unpack(duplicate_map)


def test_unpack_enforces_element_budget_with_generator_object_pairs_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_generator_pairs_hook(monkeypatch)

    oversized_nested = msgspec.msgpack.encode([[{}] * 128] * 128)
    with pytest.raises(ValueError, match="container element budget"):
        numpy_msgpack.unpack(oversized_nested)
