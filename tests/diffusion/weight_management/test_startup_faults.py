# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fault-injection and failure-cleanup tests for RFC 01-5."""

from __future__ import annotations

import logging
import traceback

import pytest

from tests.diffusion.weight_management.fakes import FakeRuntimeFactory, make_startup_context, run_startup
from vllm_omni.diffusion.weight_management.errors import (
    STEP_ERROR_TYPES,
    LifecycleError,
)
from vllm_omni.diffusion.weight_management.interfaces import LoadState
from vllm_omni.diffusion.weight_management.startup import run_unified_startup

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


PRE_WRITE_POINTS = {
    "construct_modules",
    "build_structure",
    "point0_topology",
    "plan",
    "preflight",
    "point1_fingerprints",
    "confirm",
    "point1_cohorts",
    "point1_elections",
    "admit",
    "allocate",
    "prepare",
    "point2_ready",
    "connect_writer",
}


@pytest.mark.parametrize("point", sorted(STEP_ERROR_TYPES))
def test_fault_at_every_startup_step_cleans_up_once(point, monkeypatch):
    if point == "point1_cohorts":
        from dataclasses import replace

        from tests.diffusion.weight_management.fakes import FakeLoader
        from vllm_omni.diffusion.weight_management.loader import WriteGroup

        preflight = FakeLoader.preflight

        def declared(loader, catalog, plan):
            result = preflight(loader, catalog, plan)
            return replace(
                result,
                expected_manifest=replace(
                    result.expected_manifest, write_groups=(WriteGroup("opaque", ("0.weight",), "tp"),)
                ),
            )

        monkeypatch.setattr(FakeLoader, "preflight", declared)
    factory = FakeRuntimeFactory()
    ctx = make_startup_context(stage_id=1)
    expected_type = STEP_ERROR_TYPES[point]

    with pytest.raises(expected_type) as exc_info:
        run_startup(ctx, factory, fail_at=point)

    err = exc_info.value
    assert err.stage_id == 1
    assert err.rank == 0
    assert err.world_size == 1
    assert str(err.__cause__) == f"failed at {point}"

    if point in PRE_WRITE_POINTS:
        assert factory.loader is None or factory.loader.writes == 0
    if factory.loader is not None:
        assert factory.loader.close_count == 1

    if point in ("point1_cohorts", "point1_elections", "admit", "allocate"):
        assert factory.hwm is not None and factory.hwm.election is not None
        assert factory.hwm.election.close_count == 1
    elif point == "prepare":
        assert factory.hwm is not None and factory.hwm.storage is not None
        assert factory.hwm.storage.close_count == 1
        assert factory.hwm.election is not None and factory.hwm.election.close_count == 0
    elif point in ("point2_ready", "connect_writer", "write", "finalize", "commit"):
        assert factory.offloader is not None and factory.offloader.transaction is not None
        assert factory.offloader.transaction.aborted == 1
        assert factory.offloader.slot_closed == 1
        assert factory.hwm is not None and factory.hwm.storage is not None
        assert factory.hwm.storage.close_count == 1
    elif point == "point3_commit":
        assert factory.offloader is not None and factory.offloader.transaction is not None
        assert factory.offloader.transaction.runtime is not None
        assert factory.offloader.transaction.runtime.close_count == 1
        assert factory.offloader.slot_closed == 1
        assert factory.hwm is not None and factory.hwm.storage is not None
        assert factory.hwm.storage.close_count == 1


def test_compile_setup_fault_warns_and_returns_committed_handle(caplog, monkeypatch):
    from unittest.mock import Mock

    from tests.diffusion.weight_management.fakes import FakeOffloader

    monkeypatch.setattr(FakeOffloader, "setup_compile", Mock(side_effect=RuntimeError("compile failed")))
    factory = FakeRuntimeFactory()
    ctx = make_startup_context(compile_enabled=True)
    with caplog.at_level(logging.WARNING):
        handle = run_startup(ctx, factory=factory)
    assert handle.state is LoadState.COMMITTED
    assert any("setup_compile failed" in rec.getMessage() for rec in caplog.records)
    handle.close()


@pytest.fixture
def cleanup_quarantine(monkeypatch):
    from vllm_omni.diffusion.weight_management import startup

    retained: list[tuple[object, ...]] = []
    monkeypatch.setattr(startup, "_runtime_failure", None)
    monkeypatch.setattr(startup, "_device_quarantine", [])
    monkeypatch.setattr(startup, "_retain_until_exit", retained.append)
    return retained


@pytest.mark.parametrize("point", ["write", "point2_ready"])
@pytest.mark.parametrize("cleanup", ["storage", "loader", "cache"])
def test_cleanup_failure_preserves_startup_error_and_confirmation(
    point, cleanup, monkeypatch, caplog, cleanup_quarantine
):
    from tests.diffusion.weight_management.fakes import FakeHostStorage, FakeLoader
    from vllm_omni.diffusion.weight_management.group import GroupConfirmation
    from vllm_omni.platforms import current_omni_platform

    factory = FakeRuntimeFactory()
    group = GroupConfirmation(world_size=1)
    exchanged = []
    exchange = group.exchange

    def record_exchange(point, message):
        exchanged.append(point)
        return exchange(point, message)

    def fail_cleanup(resource=None):
        raise OSError(f"{cleanup} cleanup failed")

    monkeypatch.setattr(group, "exchange", record_exchange)
    if cleanup == "storage":
        monkeypatch.setattr(FakeHostStorage, "close", fail_cleanup)
    elif cleanup == "loader":
        monkeypatch.setattr(FakeLoader, "close", fail_cleanup)
    else:
        monkeypatch.setattr(current_omni_platform, "empty_cache", fail_cleanup)
    context = make_startup_context(stage_id=7)
    with caplog.at_level(logging.ERROR), pytest.raises(STEP_ERROR_TYPES[point]) as caught:
        run_startup(context, factory, group, fail_at=point)
    error = caught.value
    assert str(error.__cause__) == f"failed at {point}"
    assert (error.stage_id, error.rank, error.world_size) == (7, 0, 1)
    assert exchanged[-1] == ("point3_commit" if point == "write" else "point2_ready")
    assert f"{cleanup} cleanup failed" in caplog.text
    assert factory.offloader is not None
    assert factory.offloader.slot_closed == 1
    if cleanup == "storage":
        assert len(cleanup_quarantine) == 1
        owner, cleanup_error = cleanup_quarantine[0]
        assert owner is factory.offloader.transaction
        assert factory.hwm is not None
        assert any(
            frame.f_locals.get("resource") is factory.hwm.storage
            for frame, _ in traceback.walk_tb(cleanup_error.__cause__.__traceback__)
        )
        from vllm_omni.diffusion.weight_management.startup import require_healthy_weight_process

        with pytest.raises(LifecycleError, match="restart the process"):
            require_healthy_weight_process()
    else:
        assert not cleanup_quarantine


class CleanupCancelled(BaseException):
    pass


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit, CleanupCancelled])
@pytest.mark.parametrize("source", ["write", "storage"])
def test_cleanup_does_not_replace_cancellation_or_enter_confirmation(
    interrupt, source, monkeypatch, cleanup_quarantine
):
    from tests.diffusion.weight_management.fakes import FakeHostStorage, FakeLoader
    from vllm_omni.diffusion.weight_management.group import GroupConfirmation

    factory = FakeRuntimeFactory()
    group = GroupConfirmation(world_size=1)
    exchanged = []
    exchange = group.exchange

    def record_exchange(point, message):
        exchanged.append(point)
        return exchange(point, message)

    def cancel(*args, **kwargs):
        raise interrupt("cancel startup")

    def fail_loader_close(loader):
        loader.close_count += 1
        raise OSError("loader cleanup failed")

    monkeypatch.setattr(group, "exchange", record_exchange)
    monkeypatch.setattr(FakeLoader, "close", fail_loader_close)
    if source == "write":
        monkeypatch.setattr(FakeLoader, "write", cancel)
    else:
        monkeypatch.setattr(FakeHostStorage, "close", cancel)
    context = make_startup_context()
    with pytest.raises(interrupt, match="cancel startup"):
        run_startup(context, factory, group, fail_at="write" if source == "storage" else None)
    assert exchanged[-1] == "point2_ready"
    assert factory.offloader is not None
    assert factory.offloader.slot_closed == 1
    assert factory.loader is not None
    assert factory.loader.close_count == 1


def test_group_setup_failure_survives_loader_close(monkeypatch):
    from tests.diffusion.weight_management.fakes import FakeLoader
    from vllm_omni.diffusion.weight_management import group

    def fail_setup(*args):
        raise RuntimeError("group construction failed")

    def fail_close(self):
        raise OSError("cleanup failed")

    monkeypatch.setattr(group, "create_allgather_groups", fail_setup)
    monkeypatch.setattr(FakeLoader, "close", fail_close)
    with pytest.raises(STEP_ERROR_TYPES["confirm"], match="group construction failed"):
        run_startup(make_startup_context(), factory=FakeRuntimeFactory())


def test_failed_write_releases_model_before_final_confirmation(monkeypatch):
    import weakref

    from tests.diffusion.weight_management.fakes import FakeLoader
    from vllm_omni.diffusion.weight_management.group import GroupConfirmation

    refs = []

    def fail_write(self, model, storage, transaction):
        refs.append(weakref.ref(model))
        raise ValueError("write failed inside the loader")

    class Channel(GroupConfirmation):
        def exchange(self, point, message):
            if point == "point3_commit":
                assert refs[0]() is None
            return super().exchange(point, message)

    monkeypatch.setattr(FakeLoader, "write", fail_write)
    with pytest.raises(STEP_ERROR_TYPES["write"]) as error:
        run_startup(make_startup_context(), factory=FakeRuntimeFactory(), group=Channel())
    assert isinstance(error.value.__cause__, ValueError)
    assert refs[0]() is None


@pytest.mark.parametrize("failure", ["host", "offloader"])
def test_factory_failure_closes_loader_once(monkeypatch, failure):
    from types import SimpleNamespace

    events = []
    loader = SimpleNamespace(close=lambda: events.append("close"))

    def fail(ctx):
        raise RuntimeError(failure)

    module = SimpleNamespace(
        create_loader=lambda ctx: loader,
        create_host_weight_manager=fail if failure == "host" else lambda ctx: object(),
        create_offloader=fail,
    )
    monkeypatch.setattr("vllm_omni.diffusion.weight_management.startup.import_module", lambda *args: module)
    with pytest.raises(STEP_ERROR_TYPES["construct_modules"], match=failure):
        run_unified_startup(make_startup_context())
    assert events == ["close"]


def test_exchange_timeout_reports_stage_id():
    from vllm_omni.diffusion.weight_management.errors import ConfirmationTimeoutError
    from vllm_omni.diffusion.weight_management.group import GroupConfirmation

    class Channel(GroupConfirmation):
        def exchange(self, point, message):
            raise ConfirmationTimeoutError("deadline", phase=point)

    with pytest.raises(ConfirmationTimeoutError) as error:
        run_startup(make_startup_context(stage_id=7), factory=FakeRuntimeFactory(), group=Channel())
    assert error.value.stage_id == 7


@pytest.mark.parametrize("cancellation", [KeyboardInterrupt, SystemExit])
def test_loader_close_cancellation_skips_confirmation(monkeypatch, cancellation):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_omni.diffusion.weight_management.group import GroupConfirmation

    exchange = Mock(side_effect=AssertionError("unexpected confirmation"))
    monkeypatch.setattr(GroupConfirmation, "exchange", exchange)
    loader = SimpleNamespace(close=Mock(side_effect=cancellation))
    module = SimpleNamespace(
        create_loader=lambda ctx: loader,
        create_host_weight_manager=Mock(side_effect=RuntimeError("host failed")),
        create_offloader=Mock(),
    )
    monkeypatch.setattr("vllm_omni.diffusion.weight_management.startup.import_module", lambda *args: module)
    with pytest.raises(cancellation):
        run_unified_startup(make_startup_context())
    exchange.assert_not_called()
