# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Observed tensor peaks follow real storage lifetimes."""

import gc

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from vllm_omni.diffusion.weight_management.loader.reader import LazyTensor, _SlicePlan

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _peak(permanent=()):
    """Use CPU as the execution device to test real allocation lifetimes cheaply."""
    from vllm_omni.diffusion.weight_management.loader.transient import WriteTransientPeak

    return WriteTransientPeak(torch.device("cpu"), permanent)


def test_views_count_backing_storage_once_without_retaining_it():
    """A strided allocation survives its original tensor only while a real view exists."""
    permanent = torch.empty(64)
    peak = _peak((permanent,))
    with peak.scope("first"):
        value = torch.empty_strided((2, 3), (8, 2))
        view = value[:1]
        weak = StorageWeakRef(value.untyped_storage())
        permanent.zero_()
        assert peak.peaks["first"] == 52
        del value
        gc.collect()
        assert not weak.expired()
        del view
        gc.collect()
        assert weak.expired()
        replacement = torch.empty(4)
        assert peak.peaks["first"] == 52
        del replacement
    with peak.scope("second"):
        other = torch.empty(2)
        assert peak.peaks == {"first": 52, "second": 8}
        del other


def test_meta_fake_empty_and_storage_less_wrappers_do_not_count():
    """Advertised shape/device is insufficient evidence of an allocated execution-device storage."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    meta = torch.empty(2, device="meta")
    lazy = LazyTensor(_SlicePlan(meta, meta), lambda plan: pytest.fail("observation read a lazy payload"))
    with FakeTensorMode():
        fake = torch.empty(1024)
    peak = _peak()
    with peak.scope("empty", (meta, lazy, fake)):
        torch.empty(0)
        torch.empty(1024, device="meta")
    assert peak.peaks == {"empty": 0}


def test_nested_lazy_scratch_is_observed_before_release():
    """The resumed observer sees short-lived actual reader scratch without duplicating destinations."""
    destination = torch.empty(2)
    peak = _peak((destination,))
    weak = []

    def read(plan):
        """Hold scratch across the real payload operation, then release it before copy returns."""
        scratch = torch.empty(1024)
        weak.append(StorageWeakRef(scratch.untyped_storage()))
        return torch.ones(2) * 2

    meta = torch.empty(2, device="meta")
    with peak.scope("dit"):
        destination.copy_(LazyTensor(_SlicePlan(meta, meta), read))
    assert destination.tolist() == [2, 2]
    assert peak.peaks == {"dit": 4112}
    assert all(reference.expired() for reference in weak)


def test_failed_scope_restores_observation_context():
    """Unwinding one layer cannot attribute later allocations or reads to that component."""
    peak = _peak()
    with pytest.raises(ValueError, match="stop"):
        with peak.scope("failed"):
            value = torch.empty(4)
            del value
            raise ValueError("stop")
    meta = torch.empty(2, device="meta")
    outside = torch.empty(2)
    outside.copy_(LazyTensor(_SlicePlan(meta, meta), lambda plan: torch.ones(2)))
    with peak.scope("next"):
        value = torch.empty(2)
        del value
    assert peak.peaks == {"failed": 16, "next": 8}
