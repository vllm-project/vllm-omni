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
  Ascend P2P fail later (HCCL RA init errors, QP timeouts, FFTS/SDMA errors);
* ``rpc_port: "auto"`` becomes a port the peer can actually dial, and a
  configured port is advertised verbatim.
"""

from __future__ import annotations

import pytest

# The NPU connector module imports the distributed connector package, and that
# package re-exports this connector. Importing the package first keeps the
# cycle from leaving a half-initialized module behind.
import vllm_omni.distributed.omni_connectors  # noqa: F401
from vllm_omni.platforms.npu.omni_connectors.yuanrong_transfer_engine_connector import (
    YuanrongTransferEngineConnector,
    _resolve_device_name,
    _resolve_optional_port,
    _resolve_pool_device,
    _resolve_port,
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


@pytest.mark.parametrize("configured", ["npu", "npu:0", "npu:3", "NPU:3"])
def test_explicit_npu_device_name_is_kept(local_rank: int, configured: str) -> None:
    """An explicit device name reaches the transfer engine verbatim."""
    assert _resolve_device_name(configured, "ascend") == configured


@pytest.mark.parametrize("configured", ["cpu", "cuda:0", "npu0", "gpu:0"])
def test_non_npu_device_name_is_rejected(local_rank: int, configured: str) -> None:
    """This connector is Ascend-only, so another platform's device is an error."""
    with pytest.raises(ValueError, match="requires an NPU device"):
        _resolve_device_name(configured, "ascend")


@pytest.mark.parametrize("configured", ["npu:", "npu:abc", "npu:-1", "npu:1:2", "npu:0x1", "npu: 1"])
def test_non_numeric_device_id_is_rejected(local_rank: int, configured: str) -> None:
    """A device id the engine cannot parse fails here, not at pool registration."""
    with pytest.raises(ValueError, match="requires a numeric NPU device id"):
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
    with pytest.raises(ValueError, match="requires an NPU memory pool"):
        _resolve_pool_device(configured)


@pytest.mark.parametrize("configured", [None, "auto", "", "  "])
def test_auto_port_resolves_to_none(configured: str | None) -> None:
    """An unset port is left to the caller, which then picks one."""
    assert _resolve_optional_port(configured, "rpc_port") is None


def test_configured_port_is_used_verbatim() -> None:
    """The advertised port has to be the one the peer dials."""
    assert _resolve_port("50051", "127.0.0.1", "rpc_port") == 50051


def test_auto_port_binds_a_dialable_port() -> None:
    """Auto binds an ephemeral port, so the port the peer gets is a real one."""
    port = _resolve_port("auto", "127.0.0.1", "rpc_port")
    assert 1 <= port <= 65535


def test_unset_env_var_in_the_port_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ports are strict: a missing environment variable fails at startup."""
    monkeypatch.delenv("VLLM_OMNI_TEST_MISSING_PORT", raising=False)
    with pytest.raises(ValueError, match="unset environment variable"):
        _resolve_optional_port("${VLLM_OMNI_TEST_MISSING_PORT}", "rpc_port")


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
