# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorBase, ECConnectorMetadata, ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory

from vllm_omni.distributed.ec_transfer.connector import (
    FALLBACK_CONNECTOR_KEY,
    FALLBACK_MODULE_PATH_KEY,
    EncoderIPCConnector,
    wrap_ec_transfer_config,
)
from vllm_omni.distributed.ec_transfer.engine import EncoderWork
from vllm_omni.distributed.ec_transfer.transport import consume_embeddings, pack_embeddings

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


class _FakeFallbackConnector(ECConnectorBase):
    """Non-ECExampleConnector backend proving EncoderIPCConnector composes any ECConnectorBase."""

    def __init__(self, vllm_config, role: ECConnectorRole):
        super().__init__(vllm_config=vllm_config, role=role)
        self.received_extra = dict(vllm_config.ec_transfer_config.ec_connector_extra_config)
        self.saved: dict[str, torch.Tensor] = {}
        self.loaded = False
        self.shutdown_called = False
        self.reset_called = False

    def start_load_caches(self, encoder_cache, **kwargs) -> None:
        self.loaded = True

    def save_caches(self, encoder_cache, mm_hash, **kwargs) -> None:
        self.saved[mm_hash] = encoder_cache[mm_hash].clone()

    def has_cache_item(self, identifier: str) -> bool:
        return identifier in self.saved

    def update_state_after_alloc(self, request, index: int) -> None:
        return

    def build_connector_meta(self, scheduler_output) -> ECConnectorMetadata:
        return ECConnectorMetadata()

    def request_finished(self, request) -> tuple[bool, dict | None]:
        return False, {"finished_by": "fake_fallback"}

    def shutdown(self) -> None:
        self.shutdown_called = True

    def reset(self) -> None:
        self.reset_called = True


def test_wrap_and_create_composes_arbitrary_ec_connector():
    base = ECTransferConfig(
        ec_connector="_FakeFallbackConnector",
        ec_connector_module_path=__name__,
        ec_role="ec_producer",
        ec_connector_extra_config={"custom_endpoint": "rdma://peer"},
    )
    wrapped = wrap_ec_transfer_config(base)
    assert wrapped.ec_connector == "EncoderIPCConnector"
    assert wrapped.ec_connector_module_path == EncoderIPCConnector.__module__
    assert wrapped.ec_connector_extra_config[FALLBACK_CONNECTOR_KEY] == "_FakeFallbackConnector"
    assert wrapped.ec_connector_extra_config[FALLBACK_MODULE_PATH_KEY] == __name__
    assert wrapped.ec_connector_extra_config["custom_endpoint"] == "rdma://peer"
    # Wrapping is idempotent.
    assert wrap_ec_transfer_config(wrapped) is wrapped

    vllm_config = SimpleNamespace(model_config=None, ec_transfer_config=wrapped)
    connector = ECConnectorFactory.create_connector(vllm_config, ECConnectorRole.WORKER)
    assert isinstance(connector, EncoderIPCConnector)
    assert isinstance(connector.fallback, _FakeFallbackConnector)
    # Internal wrapper keys are stripped before creating the fallback backend.
    assert connector.fallback.received_extra == {"custom_endpoint": "rdma://peer"}
    assert connector.request_finished(Mock()) == (False, {"finished_by": "fake_fallback"})

    meta = ECConnectorMetadata()
    connector.bind_connector_metadata(meta)
    assert connector.fallback._connector_metadata is meta
    connector.clear_connector_metadata()
    assert connector.fallback._connector_metadata is None

    connector.start_load_caches({})
    assert hasattr(connector, "reset")
    assert not hasattr(connector, "nonexistent_optional_hook")
    connector.reset()
    connector.shutdown()
    assert connector.fallback.loaded and connector.fallback.reset_called and connector.fallback.shutdown_called

    # Direct unwrapped construction still respects a custom fallback connector.
    direct = EncoderIPCConnector(SimpleNamespace(model_config=None, ec_transfer_config=base), ECConnectorRole.WORKER)
    assert isinstance(direct.fallback, _FakeFallbackConnector)


def test_ipc_connector_publishes_to_slot_or_delegates_to_fallback(tmp_path):
    transfer = wrap_ec_transfer_config(
        ECTransferConfig(
            ec_connector="_FakeFallbackConnector",
            ec_connector_module_path=__name__,
            ec_role="ec_producer",
        )
    )
    config = SimpleNamespace(model_config=None, ec_transfer_config=transfer)
    connector = EncoderIPCConnector(config, ECConnectorRole.WORKER)
    fallback = connector.fallback
    assert isinstance(fallback, _FakeFallbackConnector)

    tensors = [torch.arange(6, dtype=torch.float32).reshape(2, 3), None, torch.ones(1, 3)]
    packed, layout, rows = pack_embeddings(tensors)
    fits = EncoderWork("patches", [])
    overflow = EncoderWork("patches", [])
    no_slot = EncoderWork("patches", [])
    empty = EncoderWork("patches", [])
    fits.descriptor = (fits.key, layout, rows)
    overflow.descriptor = (overflow.key, layout, rows)
    no_slot.descriptor = (no_slot.key, layout, rows)
    empty.descriptor = (None, layout, [None])
    fits.slot = Mock(buffer=torch.empty(packed.nbytes, dtype=torch.uint8))
    overflow.slot = Mock(buffer=torch.full((4,), 9, dtype=torch.uint8))
    connector.pending_by_key = {w.key: w for w in (fits, overflow, no_slot, empty)}

    cache = {
        fits.key: packed,
        overflow.key: packed,
        no_slot.key: packed,
        empty.key: packed[:0],
        "untracked": torch.ones(2, 2),
    }
    connector.save_caches(cache, fits.key)
    assert isinstance(fits.descriptor[0], dict)
    assert fits.key not in fallback.saved
    torch.testing.assert_close(consume_embeddings(None, tmp_path, fits.descriptor, fits.slot.buffer), tensors)

    connector.save_caches(cache, overflow.key)
    assert overflow.key in fallback.saved and (overflow.slot.buffer == 9).all()

    connector.save_caches(cache, no_slot.key)
    assert no_slot.key in fallback.saved

    connector.save_caches(cache, empty.key)
    assert empty.key not in fallback.saved

    connector.save_caches(cache, "untracked")
    assert "untracked" in fallback.saved


def test_ipc_connector_rejects_self_wrap():
    transfer = ECTransferConfig(
        ec_connector="EncoderIPCConnector",
        ec_connector_module_path=EncoderIPCConnector.__module__,
        ec_role="ec_producer",
        ec_connector_extra_config={FALLBACK_CONNECTOR_KEY: "EncoderIPCConnector"},
    )
    config = SimpleNamespace(model_config=None, ec_transfer_config=transfer)
    with pytest.raises(ValueError, match="wrap itself"):
        EncoderIPCConnector(config, ECConnectorRole.WORKER)


def test_ipc_connector_records_unexpected_slot_copy_error_on_work():
    connector = EncoderIPCConnector.__new__(EncoderIPCConnector)
    connector._fallback = Mock()
    work = EncoderWork("patches", [])
    packed, layout, rows = pack_embeddings([torch.ones(1, 2)])
    work.descriptor = (work.key, layout, rows)
    work.slot = Mock(buffer=Mock(numel=Mock(return_value=packed.nbytes), device=packed.device))
    work.slot.buffer.__getitem__ = Mock(side_effect=TypeError("slot copy failed"))
    connector.pending_by_key = {work.key: work}
    connector.save_caches({work.key: packed}, work.key)
    assert work.error is not None and "slot copy failed" in work.error
