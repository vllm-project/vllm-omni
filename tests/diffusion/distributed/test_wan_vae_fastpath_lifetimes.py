# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Backported cache lifetime and padding-policy regressions for the 0.28 fast path."""

import weakref

import pytest
import torch

from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import forwards as fp

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def cpu_assembly(monkeypatch):
    """Run the verdict paths on CPU using PyTorch in place of Triton assembly."""
    monkeypatch.setattr(fp, "_kernels_allowed", lambda x: True)

    def cat_time(x, cache_x, pad_front, keep_cache_frames=0):
        history = 0 if cache_x is None else cache_x.shape[2]
        zeros = x.new_zeros((*x.shape[:2], pad_front - history, *x.shape[3:]))
        assembled = torch.cat([zeros, *([] if cache_x is None else [cache_x]), x], dim=2)
        return (assembled, assembled[:, :, -keep_cache_frames:].clone()) if keep_cache_frames else assembled

    def cat_pad(x, cache_x, padding, keep_cache_frames=0, channels_last_output=False):
        in_time = cat_time(x, cache_x, padding[4])
        assembled = torch.nn.functional.pad(in_time, (*padding[:4], 0, 0))
        if channels_last_output:
            assembled = assembled.contiguous(memory_format=torch.channels_last_3d)
        return (assembled, in_time[:, :, -keep_cache_frames:].clone()) if keep_cache_frames else assembled

    monkeypatch.setattr(fp.dm, "cat_time_5d", cat_time)
    monkeypatch.setattr(fp.dm, "cat_pad_5d", cat_pad)


@torch.no_grad()
@pytest.mark.parametrize("prepad", [False, True])
def test_replaced_cache_is_released_before_convolution(cpu_assembly, monkeypatch, prepad: bool) -> None:
    conv = fp.WanCausalConv3d(2, 2, 3, padding=1)
    x = torch.ones(1, 2, 2, 3, 4)
    slots = [torch.ones_like(x)]
    old_cache = weakref.ref(slots[0])
    key = (tuple(x.shape), slots[0].shape[2], x.dtype, fp._layout_tag(x))
    monkeypatch.setattr(fp, "_SPATIAL_PAD_VERDICTS", weakref.WeakKeyDictionary({conv: {key: not prepad}}))
    conv3d = fp.F.conv3d

    def checked_conv(*args, **kwargs):
        assert old_cache() is None, "replaced history must not overlap the convolution output"
        assert slots[0].shape == x.shape
        return conv3d(*args, **kwargs)

    monkeypatch.setattr(fp.F, "conv3d", checked_conv)
    output = fp._run_cached_causal_conv(conv, x, slots, 0)
    assert output.shape == x.shape


@torch.no_grad()
@pytest.mark.parametrize("channels_last,verify", [(False, True), (True, True), (True, False)])
def test_spatial_probe_policy_preserves_exact_paths(monkeypatch, channels_last: bool, verify: bool) -> None:
    conv = fp.WanCausalConv3d(2, 2, 3, padding=1)
    setattr(conv, fp.CFG_ATTR, fp.FastPathConfig(channels_last=channels_last, verify_spatial_padding=verify))
    assembled = torch.ones(1, 2, 4, 3, 4)
    probes = []

    def reject(*args):
        probes.append(True)
        return False

    monkeypatch.setattr(fp, "_bitwise_equal", reject)
    verdicts: dict[tuple[str], bool] = {}
    output = fp._conv_with_spatial_padding(conv, assembled, conv.bias, verdicts, ("shape",))
    if channels_last and not verify:
        assert not probes
        assert not verdicts
        expected = fp.F.conv3d(assembled, conv.weight, conv.bias, padding=(0, 1, 1))
    else:
        assert probes == [True]
        assert verdicts == {("shape",): False}
        expected = fp.F.conv3d(fp.F.pad(assembled, (1, 1, 1, 1, 0, 0)), conv.weight, conv.bias)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@torch.no_grad()
def test_conv_out_releases_previous_history(cpu_assembly, monkeypatch):
    conv = fp.WanCausalConv3d(2, 2, 3, padding=1)
    x = torch.ones(1, 2, 2, 3, 4)
    slots = [torch.ones_like(x)]
    old_cache = weakref.ref(slots[0])
    expected = conv(x, slots[0])
    monkeypatch.setattr(fp, "_CONV_OUT_LAYOUT_VERDICTS", weakref.WeakKeyDictionary())
    conv3d = fp.F.conv3d

    def checked_conv(*args, **kwargs):
        assert old_cache() is None
        return conv3d(*args, **kwargs)

    monkeypatch.setattr(fp.F, "conv3d", checked_conv)
    output = fp._run_conv_out_channels_last(conv, x, slots, 0)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
