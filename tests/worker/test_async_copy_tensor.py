# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for asynchronous worker host copies."""

import pytest
import torch

import vllm_omni.worker.omni_ar_model_runner as omni_ar_model_runner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeStream:
    pass


@pytest.mark.parametrize("pin_memory", [False, True])
def test_cpu_copy_records_source_lifetime_only_while_async(mocker, pin_memory):
    source = mocker.Mock(spec=torch.Tensor)
    source.detach.return_value = source
    source.device = torch.device("cuda")
    source.layout = torch.strided
    source.is_quantized = False
    destination = mocker.Mock(spec=torch.Tensor)
    mocker.patch.object(torch, "empty_like", return_value=destination)
    stream = _FakeStream()

    result = omni_ar_model_runner._async_copy_tensor(source, copy_stream=stream, pin_memory=pin_memory)

    assert result is destination
    destination.copy_.assert_called_once_with(source, non_blocking=pin_memory)
    if pin_memory:
        source.record_stream.assert_called_once_with(stream)
    else:
        source.record_stream.assert_not_called()


def test_async_copy_mm_preserves_nested_payload_dtypes_and_detaches():
    non_contig = torch.arange(12, dtype=torch.float16).reshape(3, 4).t()
    assert not non_contig.is_contiguous()
    grad_tensor = torch.tensor([1.5, -2.5], dtype=torch.float32, requires_grad=True)
    payload = {
        "nested": {"inner_tensor": non_contig, "inner_scalar": "keep-me"},
        "list_of_tensors": [torch.tensor([1.0, 2.0]), "marker", torch.tensor([3.0, 4.0])],
        "grad_key": grad_tensor,
        "scalar": 42,
    }

    result = omni_ar_model_runner._async_copy_mm(payload, pin_memory=False)

    inner = result["nested"]["inner_tensor"]
    assert inner.dtype == non_contig.dtype
    assert inner.shape == non_contig.shape
    assert torch.equal(inner, non_contig)
    non_contig.zero_()
    assert not torch.equal(inner, non_contig)
    assert result["nested"]["inner_scalar"] == "keep-me"

    lst = result["list_of_tensors"]
    assert torch.equal(lst[0], torch.tensor([1.0, 2.0]))
    assert lst[1] == "marker"
    assert torch.equal(lst[2], torch.tensor([3.0, 4.0]))

    assert result["grad_key"].requires_grad is False
    assert torch.equal(result["grad_key"], grad_tensor.detach())

    assert result["scalar"] == 42
