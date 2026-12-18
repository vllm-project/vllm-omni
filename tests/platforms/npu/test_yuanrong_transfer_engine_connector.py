# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contract tests for the Yuanrong TransferEngine connector configuration.

The connector resolves its device, its transfer pool and its ports from the
recipe before it registers any memory, and that resolution *is* the
cross-process contract: the receiver dials the port the sender advertises, and
the sender registers its pool on the device the transfer engine is told to
use. ``docs/design/feature/omni_connectors/yuanrong_transfer_engine_connector.md``
states the rules; these cases pin them so a change that breaks one fails on a
CPU host instead of on a 4-card Ascend run.

Nothing here needs an NPU, a Yuanrong runtime or a peer process:

* ``device_name: "auto"`` resolves to the worker's own logical NPU, and only
  for the Ascend protocols; a name that is not an NPU is rejected, because
  this connector is Ascend-only and the name reaches the transfer engine
  verbatim. An ``npu:<id>`` suffix has to be a non-negative integer that the
  process can actually address, so a typo or a card that does not exist fails
  at startup instead of at pool registration;
* ``memory_pool_device`` has to be an NPU pool -- the design doc states that a
  CPU pool is rejected for this connector, because CPU pool registration makes
  Ascend P2P fail later (HCCL RA init errors, QP timeouts, FFTS/SDMA errors) --
  and its ``npu:<id>`` suffix follows the same id rules as ``device_name``;
* ``rpc_port: "auto"`` becomes a port the peer can actually dial, and a
  configured port is advertised verbatim.
* an unset environment variable in the device fields is a recipe typo, and it
  fails at startup like the port fields already do.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

# The NPU connector module imports the distributed connector package, and that
# package re-exports this connector. Importing the package first keeps the
# cycle from leaving a half-initialized module behind.
import vllm_omni.distributed.omni_connectors  # noqa: F401
from vllm_omni.platforms.npu.omni_connectors.yuanrong_transfer_engine_connector import (
    YuanrongTransferEngineConnector,
    _resolve_device_name,
    _resolve_pool_device,
    _visible_npu_device_count,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_CONNECTOR_MODULE = "vllm_omni.platforms.npu.omni_connectors.yuanrong_transfer_engine_connector"
LOCAL_RANK = 3
DEVICE_COUNT = 4


@pytest.fixture
def local_rank(monkeypatch) -> int:
    """Pin the worker's local rank so the resolved device name is deterministic."""
    monkeypatch.setattr(f"{_CONNECTOR_MODULE}.get_connector_local_rank", lambda: LOCAL_RANK)
    return LOCAL_RANK


@pytest.fixture(autouse=True)
def visible_device_count(monkeypatch) -> int:
    """Pin the number of NPUs this process can address.

    The count comes from the local runtime, so it is unknown on a CPU host.
    Pinning it keeps the device id rules deterministic on any machine.
    """
    monkeypatch.setattr(f"{_CONNECTOR_MODULE}._visible_npu_device_count", lambda: DEVICE_COUNT)
    return DEVICE_COUNT


@pytest.mark.parametrize("protocol", ["ascend", "hccl", "npu"])
def test_auto_device_name_resolves_to_the_local_npu(local_rank: int, protocol: str) -> None:
    """ "auto" means this worker's own logical NPU on the Ascend protocols."""
    assert _resolve_device_name("auto", protocol) == f"npu:{local_rank}"


def test_auto_device_name_is_empty_for_other_protocols(local_rank: int) -> None:
    """A protocol that is not Ascend asks for no device at all."""
    assert _resolve_device_name("auto", "tcp") == ""


@pytest.mark.parametrize("configured", ["npu", "npu:0", "npu:3"])
def test_explicit_npu_device_name_is_kept(local_rank: int, configured: str) -> None:
    """An explicit device name reaches the transfer engine as it is."""
    assert _resolve_device_name(configured, "ascend") == configured


def test_device_name_is_canonicalized_to_lower_case(local_rank: int) -> None:
    """The engine is given one spelling of an NPU device, not two."""
    assert _resolve_device_name("NPU:3", "ascend") == "npu:3"
    assert _resolve_device_name("NPU", "ascend") == "npu"


@pytest.mark.parametrize("configured", ["cpu", "cuda:0", "npu0", "gpu:0"])
def test_non_npu_device_name_is_rejected(local_rank: int, configured: str) -> None:
    """This connector is Ascend-only, so another platform's device is an error."""
    with pytest.raises(ValueError, match="requires an NPU device for device_name"):
        _resolve_device_name(configured, "ascend")


@pytest.mark.parametrize("configured", ["npu:", "npu:abc", "npu:-1", "npu:1:2", "npu:0x1", "npu: 1"])
def test_non_numeric_device_id_is_rejected(local_rank: int, configured: str) -> None:
    """A device id the engine cannot parse fails here, not at pool registration."""
    with pytest.raises(ValueError, match="requires a numeric NPU device id for device_name"):
        _resolve_device_name(configured, "ascend")


@pytest.mark.parametrize("configured", ["npu:4", "npu:8"])
def test_out_of_range_device_id_is_rejected(local_rank: int, configured: str) -> None:
    """A card this process cannot address fails here, not at pool registration."""
    with pytest.raises(ValueError, match="NPU device id .* is out of range"):
        _resolve_device_name(configured, "ascend")


def test_device_id_range_is_skipped_when_the_count_is_unknown(local_rank: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a device count the id is only checked for being a number."""
    monkeypatch.setattr(f"{_CONNECTOR_MODULE}._visible_npu_device_count", lambda: None)
    assert _resolve_device_name("npu:8", "ascend") == "npu:8"


def test_a_reported_zero_device_count_is_a_known_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """A runtime that reports zero visible NPUs answers the question; it is not "unknown"."""
    monkeypatch.setattr(torch, "npu", SimpleNamespace(device_count=lambda: 0), raising=False)
    assert _visible_npu_device_count() == 0


def test_every_device_id_is_out_of_range_when_no_npu_is_visible(
    local_rank: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a host that can address no NPU, an id fails here instead of inside the engine.

    The case goes through the real count helper with a runtime that reports 0,
    so a helper that answers "unknown" for a known zero fails here. ``auto``
    names this worker's own device and is rejected for the same reason; a name
    without an id ("npu", the default pool) names no card, so the count does
    not apply to it.
    """
    monkeypatch.setattr(f"{_CONNECTOR_MODULE}._visible_npu_device_count", _visible_npu_device_count)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(device_count=lambda: 0), raising=False)
    for configured in ("npu:0", "npu:5"):
        with pytest.raises(ValueError, match="NPU device id .* is out of range"):
            _resolve_device_name(configured, "ascend")
    with pytest.raises(ValueError, match="NPU device id .* is out of range"):
        _resolve_pool_device("npu:5")
    with pytest.raises(ValueError, match="NPU device id .* is out of range"):
        _resolve_device_name("auto", "ascend")
    assert _resolve_device_name("npu", "ascend") == "npu"
    assert _resolve_pool_device(None) == "npu"


def test_masked_logical_device_indices_use_the_visible_count(local_rank: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A masked host only accepts the ids that are still visible.

    ``ASCEND_RT_VISIBLE_DEVICES`` hides cards from the process, so the ids are
    logical: with two of four cards visible, ``npu:0`` and ``npu:1`` are the
    only addressesable ones and the physical id ``npu:4`` is not a device.
    """
    monkeypatch.setattr(f"{_CONNECTOR_MODULE}._visible_npu_device_count", lambda: 2)
    assert _resolve_device_name("npu:0", "ascend") == "npu:0"
    assert _resolve_device_name("npu:1", "ascend") == "npu:1"
    with pytest.raises(ValueError, match="is out of range"):
        _resolve_device_name("npu:2", "ascend")
    with pytest.raises(ValueError, match="is out of range"):
        _resolve_device_name("npu:4", "ascend")


def test_auto_device_name_is_rejected_when_the_local_rank_is_masked_out(
    local_rank: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker that cannot address its own logical NPU fails at startup."""
    monkeypatch.setattr(f"{_CONNECTOR_MODULE}._visible_npu_device_count", lambda: 1)
    with pytest.raises(ValueError, match="is out of range"):
        _resolve_device_name("auto", "ascend")


def test_unresolved_device_env_var_is_rejected(local_rank: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unset environment variable is a recipe typo, not a device name."""
    monkeypatch.delenv("VLLM_OMNI_TEST_MISSING_DEVICE", raising=False)
    with pytest.raises(ValueError, match="unset environment variable"):
        _resolve_device_name("${VLLM_OMNI_TEST_MISSING_DEVICE}", "ascend")


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        (None, "npu"),
        ("auto", "npu"),
        ("", "npu"),
        ("npu", "npu"),
        ("npu:2", "npu:2"),
        ("NPU:3", "npu:3"),
    ],
)
def test_npu_memory_pool_is_accepted(configured: str | None, expected: str) -> None:
    """The pool device has to be an NPU, and "auto" means the plain NPU pool."""
    assert _resolve_pool_device(configured) == expected


@pytest.mark.parametrize("configured", ["cpu", "cuda:0", "npu0"])
def test_non_npu_memory_pool_is_rejected(configured: str) -> None:
    """A CPU pool is rejected: it makes Ascend P2P fail later, not here."""
    with pytest.raises(ValueError, match="requires an NPU device for memory_pool_device"):
        _resolve_pool_device(configured)


@pytest.mark.parametrize("configured", ["npu:", "npu:abc"])
def test_non_numeric_pool_device_id_is_rejected(configured: str) -> None:
    """The pool is registered on a device id, so its id follows the same rules."""
    with pytest.raises(ValueError, match="requires a numeric NPU device id for memory_pool_device"):
        _resolve_pool_device(configured)


def test_out_of_range_pool_device_id_is_rejected() -> None:
    """A pool on a card this process cannot address fails at startup."""
    with pytest.raises(ValueError, match="NPU device id .* is out of range"):
        _resolve_pool_device("npu:8")


def test_unresolved_pool_env_var_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unset environment variable is a recipe typo, not a pool device."""
    monkeypatch.delenv("VLLM_OMNI_TEST_MISSING_POOL", raising=False)
    with pytest.raises(ValueError, match="unset environment variable"):
        _resolve_pool_device("${VLLM_OMNI_TEST_MISSING_POOL}")


@pytest.mark.parametrize("configured", [None, "auto", "", "  "])
def test_auto_port_resolves_to_none(configured: str | None) -> None:
    """An unset port is left to the caller, which then picks one."""
    assert YuanrongTransferEngineConnector._resolve_optional_port(configured, "rpc_port") is None


def test_configured_port_is_used_verbatim() -> None:
    """The advertised port has to be the one the peer dials."""
    assert YuanrongTransferEngineConnector._resolve_port("50051", "127.0.0.1", "rpc_port") == 50051


def test_auto_port_binds_a_dialable_port() -> None:
    """Auto binds an ephemeral port, so the port the peer gets is a real one."""
    port = YuanrongTransferEngineConnector._resolve_port("auto", "127.0.0.1", "rpc_port")
    assert 1 <= port <= 65535


def test_unset_env_var_in_the_port_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ports are strict: a missing environment variable fails at startup."""
    monkeypatch.delenv("VLLM_OMNI_TEST_MISSING_PORT", raising=False)
    with pytest.raises(ValueError, match="unset environment variable"):
        YuanrongTransferEngineConnector._resolve_optional_port("${VLLM_OMNI_TEST_MISSING_PORT}", "rpc_port")


class _FailedResult:
    """A transfer engine result that reports an error."""

    def is_error(self) -> bool:
        return True

    def to_string(self) -> str:
        return "HCCL error 507035"


def test_failed_transfer_result_raises_with_the_action() -> None:
    """A failed engine call names the action, so the log says which one failed."""
    with pytest.raises(RuntimeError, match="put failed: HCCL error 507035"):
        YuanrongTransferEngineConnector._ensure_result_ok(_FailedResult(), "put")


class _EngineStub:
    """A transfer engine stand-in that records whether it was ever built."""

    instances = 0

    def __init__(self) -> None:
        type(self).instances += 1


def _startup_config(**overrides: object) -> dict[str, object]:
    """A configuration that reaches the device resolution without any I/O."""
    config: dict[str, object] = {
        "host": "127.0.0.1",
        "zmq_port": "50051",
        "rpc_port": "50052",
        "device_name": "auto",
        "memory_pool_device": "npu",
    }
    config.update(overrides)
    return config


def test_startup_rejects_a_device_name_the_engine_could_not_resolve(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unusable device name fails while the connector starts, not later.

    The transfer engine is stubbed out: the point of the case is that the
    configuration is rejected before any engine, socket or card is touched.
    """
    monkeypatch.setattr(f"{_CONNECTOR_MODULE}.TransferEngine", _EngineStub)
    _EngineStub.instances = 0
    with pytest.raises(ValueError, match="requires a numeric NPU device id for device_name"):
        YuanrongTransferEngineConnector(_startup_config(device_name="npu:abc"))
    assert _EngineStub.instances == 0


def test_startup_rejects_a_memory_pool_on_another_platform(local_rank: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A CPU pool fails while the connector starts, not inside the engine.

    The rank is pinned on purpose: ``device_name`` stays on ``auto`` here, so
    the device is resolved first, and an ambient ``LOCAL_RANK`` from the host
    would otherwise decide which of the two rejections the case sees.
    """
    monkeypatch.setattr(f"{_CONNECTOR_MODULE}.TransferEngine", _EngineStub)
    _EngineStub.instances = 0
    with pytest.raises(ValueError, match="requires an NPU device for memory_pool_device"):
        YuanrongTransferEngineConnector(_startup_config(memory_pool_device="cpu"))
    assert _EngineStub.instances == 0


def test_startup_rejects_a_masked_out_device_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """A device id outside the visible range fails while the connector starts."""
    monkeypatch.setattr(f"{_CONNECTOR_MODULE}.TransferEngine", _EngineStub)
    monkeypatch.setattr(f"{_CONNECTOR_MODULE}._visible_npu_device_count", lambda: 2)
    _EngineStub.instances = 0
    with pytest.raises(ValueError, match="is out of range"):
        YuanrongTransferEngineConnector(_startup_config(device_name="npu:4"))
    assert _EngineStub.instances == 0


@pytest.mark.parametrize("field", ["device_name", "memory_pool_device"])
def test_startup_rejects_an_unset_env_var(local_rank: int, monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    """An unset environment variable fails while the connector starts.

    The constructor expands the whole configuration before it resolves the
    fields, so this case goes through the constructor instead of through the
    resolvers: it pins that the strict expansion still fires *after* that
    pre-expansion, and that it fires before the engine is built.
    """
    monkeypatch.setattr(f"{_CONNECTOR_MODULE}.TransferEngine", _EngineStub)
    monkeypatch.delenv("VLLM_OMNI_TEST_MISSING_STARTUP", raising=False)
    _EngineStub.instances = 0
    config = _startup_config(**{field: "${VLLM_OMNI_TEST_MISSING_STARTUP}"})
    with pytest.raises(ValueError, match="unset environment variable"):
        YuanrongTransferEngineConnector(config)
    assert _EngineStub.instances == 0
